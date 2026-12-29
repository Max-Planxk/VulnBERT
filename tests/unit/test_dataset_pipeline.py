"""Unit tests for the VulnBERT dataset engineering pipeline.

Verifies schema integrity, AST syntax cleaning, CWE label normalization,
SHA-256 exact deduplication, MinHash near-deduplication, atomic pair binding,
and strict repository-disjoint partitioning using deterministic fixtures.
"""

import unittest
import uuid

from ml.datasets.cvefixes_ingest import CVEFixesPipeline
from ml.datasets.schema import NormalizedSample
from ml.preprocessing.cleaner import CodeSyntaxStatus, PythonSyntaxCleaner
from ml.preprocessing.deduplication import ExactDeduplicator, MinHashNearDeduplicator
from ml.preprocessing.splitter import RepositoryDisjointSplitter
from security.cwe import VulnerabilityCategory


class TestDatasetEngineering(unittest.TestCase):
    """Test suite verifying correctness and anti-leakage invariants of dataset components."""

    def setUp(self) -> None:
        """Create deterministic sample fixtures."""
        self.code_sqli_vuln = (
            "def query_user(cursor, username):\n"
            "    sql = f'SELECT * FROM users WHERE name = {username}'\n"
            "    cursor.execute(sql)\n"
            "    return cursor.fetchall()"
        )
        self.code_sqli_safe = (
            "def query_user(cursor, username):\n"
            "    sql = 'SELECT * FROM users WHERE name = ?'\n"
            "    cursor.execute(sql, (username,))\n"
            "    return cursor.fetchall()"
        )
        self.code_cmd_vuln = (
            "def run_command(host):\n"
            "    import subprocess\n"
            "    return subprocess.run(f'ping {host}', shell=True)"
        )
        self.code_cmd_safe = (
            "def run_command(host):\n"
            "    import subprocess\n"
            "    return subprocess.run(['ping', host], shell=False)"
        )

    def test_schema_validation_and_hashing(self) -> None:
        """Verify that NormalizedSample computes valid SHA-256 hashes and catches violations."""
        h = NormalizedSample.compute_hash(self.code_sqli_vuln)
        sample = NormalizedSample(
            sample_id=str(uuid.uuid4()),
            dataset_source="test_source",
            repository_id="org/repo",
            repository_url="https://github.com/org/repo",
            commit_hash="abc123",
            file_path="app/db.py",
            function_name="query_user",
            language="python",
            code=self.code_sqli_vuln,
            code_hash_sha256=h,
            is_vulnerable=True,
            vulnerability_category=VulnerabilityCategory.SQL_INJECTION.value,
            cwe_id="CWE-89",
        )
        self.assertTrue(sample.validate())

        # Test tampering with hash
        sample.code_hash_sha256 = "invalid_tampered_hash"
        with self.assertRaises(ValueError):
            sample.validate()

    def test_python_syntax_cleaner(self) -> None:
        """Verify ast.parse syntax validation, diff marker stripping, and rejection."""
        # 1. Valid python
        status, code, err = PythonSyntaxCleaner.validate_syntax(self.code_sqli_vuln)
        self.assertEqual(status, CodeSyntaxStatus.VALID_PYTHON)
        self.assertIsNotNone(code)
        self.assertIsNone(err)

        # 2. Syntax error
        broken_code = "def broken_func(x\n    return x +"
        status, _, err = PythonSyntaxCleaner.validate_syntax(broken_code)
        self.assertEqual(status, CodeSyntaxStatus.INVALID_PYTHON)
        self.assertIn("SyntaxError", err or "")

        # 3. Non-code / HTML
        html_code = "<html><body>Error 404</body></html>"
        status, _, _ = PythonSyntaxCleaner.validate_syntax(html_code)
        self.assertEqual(status, CodeSyntaxStatus.NON_CODE)

        # 4. Empty code
        status, _, _ = PythonSyntaxCleaner.validate_syntax("   \n\t  ")
        self.assertEqual(status, CodeSyntaxStatus.EMPTY)

        # 5. Diff markers
        diff_code = (
            "diff --git a/file.py b/file.py\n"
            "@@ -1,3 +1,3 @@\n"
            "-def old_func():\n"
            "+def new_func():\n"
            "+    return 42\n"
        )
        status, clean, _ = PythonSyntaxCleaner.validate_syntax(diff_code)
        self.assertEqual(status, CodeSyntaxStatus.VALID_PYTHON)
        self.assertIn("def new_func():", clean or "")

    def test_cwe_label_normalization(self) -> None:
        """Verify that pipeline maps upstream CWE strings to project categories without duplication."""
        pipeline = CVEFixesPipeline(data_root="data")

        # Vulnerable samples
        cwe_norm, cat = pipeline.map_cwe_and_category("cwe-89", is_vulnerable=True)
        self.assertEqual(cwe_norm, "CWE-89")
        self.assertEqual(cat, VulnerabilityCategory.SQL_INJECTION.value)

        cwe_norm, cat = pipeline.map_cwe_and_category("79", is_vulnerable=True)
        self.assertEqual(cwe_norm, "CWE-79")
        self.assertEqual(cat, VulnerabilityCategory.CROSS_SITE_SCRIPTING.value)

        cwe_norm, cat = pipeline.map_cwe_and_category("CWE-78", is_vulnerable=True)
        self.assertEqual(cat, VulnerabilityCategory.COMMAND_INJECTION.value)

        cwe_norm, cat = pipeline.map_cwe_and_category("CWE-22", is_vulnerable=True)
        self.assertEqual(cat, VulnerabilityCategory.PATH_TRAVERSAL.value)

        cwe_norm, cat = pipeline.map_cwe_and_category("CWE-798", is_vulnerable=True)
        self.assertEqual(cat, VulnerabilityCategory.HARDCODED_CREDENTIALS.value)

        # Safe sample always gets category SAFE
        _, safe_cat = pipeline.map_cwe_and_category("CWE-89", is_vulnerable=False)
        self.assertEqual(safe_cat, "SAFE")

    def test_exact_deduplication(self) -> None:
        """Verify that exact identical code snippets are deduplicated with report tracking."""
        h1 = NormalizedSample.compute_hash(self.code_sqli_vuln)
        h2 = NormalizedSample.compute_hash(self.code_cmd_vuln)

        s1 = NormalizedSample(
            sample_id="id-1",
            dataset_source="test",
            repository_id="repo-1",
            repository_url=None,
            commit_hash=None,
            file_path=None,
            function_name=None,
            language="python",
            code=self.code_sqli_vuln,
            code_hash_sha256=h1,
            is_vulnerable=True,
            vulnerability_category="SQL_INJECTION",
        )
        s2 = NormalizedSample(
            sample_id="id-2",  # Duplicate of s1 in different repo
            dataset_source="test",
            repository_id="repo-2",
            repository_url=None,
            commit_hash=None,
            file_path=None,
            function_name=None,
            language="python",
            code=self.code_sqli_vuln,
            code_hash_sha256=h1,
            is_vulnerable=True,
            vulnerability_category="SQL_INJECTION",
        )
        s3 = NormalizedSample(
            sample_id="id-3",
            dataset_source="test",
            repository_id="repo-3",
            repository_url=None,
            commit_hash=None,
            file_path=None,
            function_name=None,
            language="python",
            code=self.code_cmd_vuln,
            code_hash_sha256=h2,
            is_vulnerable=True,
            vulnerability_category="COMMAND_INJECTION",
        )

        dedup_samples, report = ExactDeduplicator.deduplicate([s1, s2, s3])
        self.assertEqual(len(dedup_samples), 2)
        self.assertEqual(report.total_samples, 3)
        self.assertEqual(report.unique_samples, 2)
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.duplicate_groups_count, 1)

    def test_near_deduplication_minhash(self) -> None:
        """Verify that MinHash catches near-duplicate functions (Jaccard >= 0.80)."""
        code_a = (
            "def authenticate_admin(username, secret_token):\n"
            "    if secret_token == 'SECRET_KEY_12345':\n"
            "        return True\n"
            "    return False"
        )
        code_b = (
            "def authenticate_user(username, secret_token):\n"
            "    if secret_token == 'SECRET_KEY_12345':\n"
            "        return True\n"
            "    return False"
        )

        s_a = NormalizedSample(
            sample_id="near-1",
            dataset_source="test",
            repository_id="repo-a",
            repository_url=None,
            commit_hash=None,
            file_path=None,
            function_name=None,
            language="python",
            code=code_a,
            code_hash_sha256=NormalizedSample.compute_hash(code_a),
            is_vulnerable=True,
            vulnerability_category="HARDCODED_CREDENTIALS",
        )
        s_b = NormalizedSample(
            sample_id="near-2",
            dataset_source="test",
            repository_id="repo-b",
            repository_url=None,
            commit_hash=None,
            file_path=None,
            function_name=None,
            language="python",
            code=code_b,
            code_hash_sha256=NormalizedSample.compute_hash(code_b),
            is_vulnerable=True,
            vulnerability_category="HARDCODED_CREDENTIALS",
        )

        deduplicator = MinHashNearDeduplicator(jaccard_threshold=0.80)
        report = deduplicator.analyze([s_a, s_b])
        self.assertEqual(report.near_duplicate_pairs_found, 1)
        self.assertEqual(report.pairs[0].relationship, "CROSS_REPO_CLONE")
        self.assertGreaterEqual(report.pairs[0].jaccard_similarity, 0.80)

    def test_repository_disjoint_splitting_and_atomic_pairs(self) -> None:
        """Verify strict repository disjointness and atomic pair co-assignment."""
        samples = []
        # Create 6 repositories, each with a paired vulnerable/fixed sample
        for i in range(1, 7):
            repo = f"owner/repo_{i}"
            v_id = f"v_{i}"
            f_id = f"f_{i}"

            code_v = f"def func_{i}(x): return f'SELECT {{x}}'"
            code_f = f"def func_{i}(x): return 'SELECT ?', (x,)"

            s_v = NormalizedSample(
                sample_id=v_id,
                dataset_source="test",
                repository_id=repo,
                repository_url=f"https://github.com/{repo}",
                commit_hash=f"hash_{i}",
                file_path="main.py",
                function_name="func",
                language="python",
                code=code_v,
                code_hash_sha256=NormalizedSample.compute_hash(code_v),
                is_vulnerable=True,
                vulnerability_category="SQL_INJECTION",
                cwe_id="CWE-89",
                paired_sample_id=f_id,
            )
            s_f = NormalizedSample(
                sample_id=f_id,
                dataset_source="test",
                repository_id=repo,
                repository_url=f"https://github.com/{repo}",
                commit_hash=f"hash_{i}",
                file_path="main.py",
                function_name="func",
                language="python",
                code=code_f,
                code_hash_sha256=NormalizedSample.compute_hash(code_f),
                is_vulnerable=False,
                vulnerability_category="SAFE",
                paired_sample_id=v_id,
            )
            samples.extend([s_v, s_f])

        splitter = RepositoryDisjointSplitter(train_ratio=0.60, val_ratio=0.20, test_ratio=0.20, random_seed=42)
        train, val, test, metrics = splitter.split(samples)

        # 1. Total samples conserved
        self.assertEqual(len(train) + len(val) + len(test), len(samples))

        # 2. Strict repository disjointness
        train_repos = {s.repository_id for s in train}
        val_repos = {s.repository_id for s in val}
        test_repos = {s.repository_id for s in test}

        self.assertTrue(train_repos.isdisjoint(val_repos), "Train and Val share repositories!")
        self.assertTrue(train_repos.isdisjoint(test_repos), "Train and Test share repositories!")
        self.assertTrue(val_repos.isdisjoint(test_repos), "Val and Test share repositories!")

        # 3. Atomic pair binding: each pair must be in the same split
        all_split_map = {s.sample_id: s.split for s in samples}
        for s in samples:
            if s.paired_sample_id:
                self.assertEqual(
                    all_split_map[s.sample_id],
                    all_split_map[s.paired_sample_id],
                    f"Pair {s.sample_id} and {s.paired_sample_id} split across partitions!",
                )


if __name__ == "__main__":
    unittest.main()
