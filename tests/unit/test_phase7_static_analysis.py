"""Unit test suite for Phase 7: Static Analysis & Heuristic Engine.

Validates:
1. Shannon Entropy Calculation & Secret Scanning:
   - Mathematical entropy calculation and charset classification.
   - Known token signatures (AWS, GitHub, Slack, Private Keys).
   - Context-aware candidate filtering and false positive suppression.
2. Intra-procedural AST Taint Tracking:
   - SQL Injection (CWE-89) detection vs. parameterization safety.
   - Command Injection (CWE-78) detection vs. argument list & shlex.quote safety.
   - Path Traversal (CWE-22) detection vs. secure_filename & basename safety.
   - Cross-Site Scripting (CWE-79) detection vs. html.escape safety.
   - Dynamic Code Execution (CWE-94) detection.
3. Heuristic Regex Rules:
   - Deserialization vulnerabilities (pickle, unsafe yaml).
   - Broken cryptography (MD5/SHA1).
   - Disabled TLS verification and active debug modes.
4. Unified Static Analysis Engine:
   - Coordinated multi-engine scanning and deduplication.
   - Syntax error resilience (graceful fallback).
5. REST API Integration:
   - POST /scan/static endpoint and payload validation guards.
"""

from __future__ import annotations

import unittest
from fastapi.testclient import TestClient

from app.main import app
from security.ast.taint import ASTTaintTracker
from security.cwe.models import SeverityLevel
from security.static_analysis.engine import StaticAnalysisEngine, default_static_engine
from security.static_analysis.entropy import (
    EntropyScanner,
    calculate_shannon_entropy,
    classify_charset,
    is_benign_candidate,
    mask_secret,
)
from security.static_analysis.models import FindingType, StaticFinding, StaticScanResult
from security.static_analysis.rules import RuleMatcher
from security.static_analysis.sanitizers import default_sanitizer_registry


class TestShannonEntropyAndSecrets(unittest.TestCase):
    """Test mathematical Shannon entropy calculation and credential heuristics."""

    def setUp(self) -> None:
        self.scanner = EntropyScanner()

    def test_shannon_entropy_calculation(self) -> None:
        """Verify Shannon entropy math for known distributions."""
        # Empty and single character strings must have 0.0 entropy
        self.assertEqual(calculate_shannon_entropy(""), 0.0)
        self.assertEqual(calculate_shannon_entropy("a"), 0.0)
        self.assertEqual(calculate_shannon_entropy("aaaaaaa"), 0.0)

        # 16 distinct characters equally distributed: H = log2(16) = 4.0
        uniform_hex = "0123456789abcdef"
        self.assertAlmostEqual(calculate_shannon_entropy(uniform_hex), 4.0, places=4)

        # Repetitive binary string: H = - (0.5 * -1 + 0.5 * -1) = 1.0
        binary_str = "01010101"
        self.assertAlmostEqual(calculate_shannon_entropy(binary_str), 1.0, places=4)

    def test_charset_classification(self) -> None:
        """Verify character set detection."""
        self.assertEqual(classify_charset("0123456789abcdefABCDEF"), "hex")
        self.assertEqual(classify_charset("AlphaNumeric123"), "alphanumeric")
        self.assertEqual(classify_charset("VGVzdEJhc2U2NEtleQ=="), "base64")
        self.assertEqual(classify_charset("Hello World! #123"), "ascii_printable")

    def test_secret_masking(self) -> None:
        """Verify secret masking hides confidential bytes while preserving identifiable edges."""
        masked = mask_secret("AKIA1234567890ABCDEF")
        self.assertTrue(masked.startswith("AKIA"))
        self.assertTrue(masked.endswith("EF"))
        self.assertIn("*" * 10, masked)
        self.assertNotIn("1234567890", masked)

    def test_benign_candidate_filtering(self) -> None:
        """Verify benign placeholders, paths, URLs, and UUIDs are suppressed."""
        self.assertTrue(is_benign_candidate("short"))
        self.assertTrue(is_benign_candidate("test1234"))
        self.assertTrue(is_benign_candidate("password"))
        self.assertTrue(is_benign_candidate("dummy_placeholder"))
        self.assertTrue(is_benign_candidate("https://api.github.com/v3/repos"))
        self.assertTrue(is_benign_candidate("/usr/local/bin/python3"))
        self.assertTrue(is_benign_candidate("123e4567-e89b-12d3-a456-426614174000"))  # UUID
        self.assertTrue(is_benign_candidate("0000000000000000"))

        # Real high-entropy candidate should NOT be suppressed
        self.assertFalse(is_benign_candidate("aF39xK92mZ01pQ88vL21"))

    def test_known_credential_pattern_scanning(self) -> None:
        """Verify detection of authoritative token formats."""
        code_aws = 'AWS_KEY = "AKIA1234567890ABCDEF"\n'
        findings_aws = self.scanner.scan(code_aws)
        self.assertEqual(len(findings_aws), 1)
        self.assertEqual(findings_aws[0].cwe_id, "CWE-798")
        self.assertEqual(findings_aws[0].severity, SeverityLevel.CRITICAL)
        self.assertIn("AKIA", findings_aws[0].snippet)

        code_github = 'token = "ghp_1234567890abcdefghijklmnopqrstuvwxyz"\n'
        findings_gh = self.scanner.scan(code_github)
        self.assertEqual(len(findings_gh), 1)
        self.assertEqual(findings_gh[0].cwe_id, "CWE-798")

        fake_slack_token = "-".join(("xoxb", "0" * 12, "0" * 12, "A" * 24))
        code_slack = f'SLACK_TOKEN = "{fake_slack_token}"\n'
        findings_slack = self.scanner.scan(code_slack)
        self.assertEqual(len(findings_slack), 1)
        self.assertEqual(findings_slack[0].cwe_id, "CWE-798")

        code_rsa = 'key = "-----BEGIN RSA PRIVATE KEY-----\\nMIIEowIBAAKCAQEA..."\n'
        findings_rsa = self.scanner.scan(code_rsa)
        self.assertEqual(len(findings_rsa), 1)
        self.assertEqual(findings_rsa[0].cwe_id, "CWE-798")

    def test_high_entropy_variable_assignment(self) -> None:
        """Verify high-entropy string assigned to sensitive variable is flagged."""
        code = 'api_key = "dGVzdF9oaWdoX2VudHJvcHlfc2VjcmV0X3ZhbHVlXzEyMzQ1Njc4OTA="\n'
        findings = self.scanner.scan(code)
        self.assertTrue(len(findings) >= 1)
        self.assertEqual(findings[0].cwe_id, "CWE-798")
        self.assertEqual(findings[0].source_variable, "api_key")

    def test_benign_dummy_assignment_not_flagged(self) -> None:
        """Verify benign test placeholder assigned to password is not flagged as high-entropy."""
        code = 'password = "changeme"\n'
        findings = self.scanner.scan(code)
        self.assertEqual(len(findings), 0)


class TestASTTaintTracking(unittest.TestCase):
    """Test intra-procedural AST taint tracking, sink checking, and sanitization."""

    def setUp(self) -> None:
        self.tracker = ASTTaintTracker(sanitizer_registry=default_sanitizer_registry)

    # --------------------------------------------------------------------------
    # SQL Injection Tests (CWE-89)
    # --------------------------------------------------------------------------
    def test_sql_injection_vulnerable_fstring(self) -> None:
        """Verify vulnerable dynamic f-string in cursor.execute is flagged."""
        code = (
            "def get_user(user_id):\n"
            "    query = f'SELECT * FROM users WHERE id = {user_id}'\n"
            "    cursor.execute(query)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-89")
        self.assertEqual(findings[0].severity, SeverityLevel.HIGH)
        self.assertEqual(findings[0].line_number, 3)

    def test_sql_injection_vulnerable_concatenation(self) -> None:
        """Verify vulnerable string concatenation passed to execute is flagged."""
        code = (
            "def search(term):\n"
            "    cursor.execute('SELECT * FROM items WHERE name = ' + term)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-89")

    def test_sql_injection_safe_parameterized(self) -> None:
        """Verify parameterized execute call with tuple arguments is SAFE."""
        code = (
            "def get_user(user_id):\n"
            "    query = 'SELECT * FROM users WHERE id = %s'\n"
            "    cursor.execute(query, (user_id,))\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 0)

    # --------------------------------------------------------------------------
    # Command Injection Tests (CWE-78)
    # --------------------------------------------------------------------------
    def test_command_injection_vulnerable_subprocess_shell_true(self) -> None:
        """Verify subprocess.run with shell=True and dynamic input is flagged."""
        code = (
            "import subprocess\n"
            "def ping(host):\n"
            "    cmd = f'ping -c 1 {host}'\n"
            "    subprocess.run(cmd, shell=True)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-78")
        self.assertEqual(findings[0].severity, SeverityLevel.CRITICAL)

    def test_command_injection_vulnerable_os_system(self) -> None:
        """Verify legacy os.system with tainted input is flagged."""
        code = (
            "import os\n"
            "def backup(target):\n"
            "    os.system('tar -czf backup.tar.gz ' + target)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-78")

    def test_command_injection_safe_shell_false_list(self) -> None:
        """Verify subprocess.run with shell=False and argument list is SAFE."""
        code = (
            "import subprocess\n"
            "def ping(host):\n"
            "    subprocess.run(['ping', '-c', '1', host], shell=False)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 0)

    def test_command_injection_safe_with_shlex_quote(self) -> None:
        """Verify command sanitized with shlex.quote() is recognized as SAFE."""
        code = (
            "import os, shlex, subprocess\n"
            "def ping(host):\n"
            "    safe_host = shlex.quote(host)\n"
            "    cmd = f'ping -c 1 {safe_host}'\n"
            "    subprocess.run(cmd, shell=True)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 0)

    # --------------------------------------------------------------------------
    # Path Traversal Tests (CWE-22)
    # --------------------------------------------------------------------------
    def test_path_traversal_vulnerable_open(self) -> None:
        """Verify open() with tainted filename is flagged."""
        code = (
            "def read_report(filename):\n"
            "    filepath = '/var/reports/' + filename\n"
            "    with open(filepath, 'r') as f:\n"
            "        return f.read()\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-22")
        self.assertEqual(findings[0].line_number, 3)

    def test_path_traversal_safe_with_secure_filename(self) -> None:
        """Verify filename sanitized with werkzeug.utils.secure_filename is SAFE."""
        code = (
            "from werkzeug.utils import secure_filename\n"
            "def read_report(filename):\n"
            "    safe_name = secure_filename(filename)\n"
            "    with open(f'/var/reports/{safe_name}', 'r') as f:\n"
            "        return f.read()\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 0)

    # --------------------------------------------------------------------------
    # Cross-Site Scripting Tests (CWE-79)
    # --------------------------------------------------------------------------
    def test_xss_vulnerable_render_template_string(self) -> None:
        """Verify render_template_string with dynamic user input is flagged."""
        code = (
            "from flask import render_template_string\n"
            "def greeting(name):\n"
            "    return render_template_string(f'<h1>Hello {name}</h1>')\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-79")

    def test_xss_safe_with_html_escape(self) -> None:
        """Verify HTML escaping with html.escape neutralizes XSS."""
        code = (
            "import html\n"
            "from flask import render_template_string\n"
            "def greeting(name):\n"
            "    safe_name = html.escape(name)\n"
            "    return render_template_string(f'<h1>Hello {safe_name}</h1>')\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 0)

    # --------------------------------------------------------------------------
    # Dynamic Code Execution Tests (CWE-94)
    # --------------------------------------------------------------------------
    def test_code_injection_vulnerable_eval(self) -> None:
        """Verify eval() invoked with dynamic parameter is flagged."""
        code = (
            "def calculate(expr):\n"
            "    return eval(expr)\n"
        )
        findings = self.tracker.scan(code)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].cwe_id, "CWE-94")
        self.assertEqual(findings[0].severity, SeverityLevel.CRITICAL)


class TestHeuristicRegexRules(unittest.TestCase):
    """Test deterministic regex and pattern rules catalog."""

    def setUp(self) -> None:
        self.matcher = RuleMatcher()

    def test_deserialization_pickle_loads(self) -> None:
        """Verify pickle.loads is flagged as CWE-502."""
        code = "import pickle\ndata = pickle.loads(user_payload)\n"
        findings = self.matcher.scan(code)
        cwe_ids = [f.cwe_id for f in findings]
        self.assertIn("CWE-502", cwe_ids)

    def test_unsafe_yaml_load(self) -> None:
        """Verify unsafe yaml.load is flagged as CWE-502."""
        code = "import yaml\nobj = yaml.load(data, Loader=yaml.Loader)\n"
        findings = self.matcher.scan(code)
        cwe_ids = [f.cwe_id for f in findings]
        self.assertIn("CWE-502", cwe_ids)

    def test_broken_crypto_md5(self) -> None:
        """Verify hashlib.md5 is flagged as CWE-327."""
        code = "import hashlib\nh = hashlib.md5(password.encode()).hexdigest()\n"
        findings = self.matcher.scan(code)
        cwe_ids = [f.cwe_id for f in findings]
        self.assertIn("CWE-327", cwe_ids)

    def test_insecure_requests_verify_false(self) -> None:
        """Verify requests with verify=False is flagged as CWE-295."""
        code = "import requests\nresp = requests.get('https://target.com', verify=False)\n"
        findings = self.matcher.scan(code)
        cwe_ids = [f.cwe_id for f in findings]
        self.assertIn("CWE-295", cwe_ids)

    def test_active_debug_mode(self) -> None:
        """Verify active debug mode is flagged as CWE-489."""
        code = "DEBUG = True\napp.run(debug=True)\n"
        findings = self.matcher.scan(code)
        cwe_ids = [f.cwe_id for f in findings]
        self.assertIn("CWE-489", cwe_ids)


class TestStaticAnalysisEngine(unittest.TestCase):
    """Test unified multi-engine static analysis coordinator and deduplication."""

    def setUp(self) -> None:
        self.engine = StaticAnalysisEngine()

    def test_multi_finding_deduplication(self) -> None:
        """Verify that AST taint and regex rules matching same line and CWE are correlated."""
        code = (
            "import os\n"
            "def run_cmd(user_input):\n"
            "    os.system(user_input)\n"
        )
        result = self.engine.scan(code)
        self.assertTrue(result.is_vulnerable)
        # Should be correlated into a single primary finding on line 3
        line_3_findings = [f for f in result.findings if f.line_number == 3]
        self.assertEqual(len(line_3_findings), 1)
        self.assertEqual(line_3_findings[0].cwe_id, "CWE-78")
        self.assertTrue(line_3_findings[0].metadata.get("multi_engine_verified", False))

    def test_syntax_error_graceful_fallback(self) -> None:
        """Verify syntax errors in source code do not crash engine and fallback to regex."""
        malformed_code = (
            "def broken_syntax(:\n"
            "    AWS_KEY = 'AKIA1234567890ABCDEF'\n"
            "    pickle.loads(payload)\n"
        )
        result = self.engine.scan(malformed_code)
        self.assertFalse(result.syntax_valid)
        self.assertTrue(result.is_vulnerable)
        # Should detect AWS key via entropy/pattern and pickle via regex
        cwe_ids = {f.cwe_id for f in result.findings}
        self.assertIn("CWE-798", cwe_ids)
        self.assertIn("CWE-502", cwe_ids)

    def test_empty_code_scan(self) -> None:
        """Verify empty or whitespace-only code returns safe scan with zero findings."""
        result = self.engine.scan("   \n\t\n  ")
        self.assertFalse(result.is_vulnerable)
        self.assertEqual(result.total_findings, 0)
        self.assertEqual(len(result.findings), 0)


class TestStaticScanAPIEndpoint(unittest.TestCase):
    """Test FastAPI POST /scan/static endpoint."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_static_scan_vulnerable_endpoint(self) -> None:
        """Verify /scan/static returns 200 with structured findings on vulnerable code."""
        code = (
            "import subprocess\n"
            "def run(user_cmd):\n"
            "    subprocess.run(user_cmd, shell=True)\n"
        )
        response = self.client.post("/scan/static", json={"code": code})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["is_vulnerable"])
        self.assertGreater(data["total_findings"], 0)
        self.assertIn("CWE-78", data["cwe_counts"])
        self.assertIsInstance(data["findings"], list)

    def test_static_scan_empty_payload_rejected(self) -> None:
        """Verify empty code payload returns 400 Bad Request."""
        response = self.client.post("/scan/static", json={"code": "   "})
        self.assertEqual(response.status_code, 400)

    def test_static_scan_oversized_payload_rejected(self) -> None:
        """Verify oversized code payload (>64 KB) returns 400 Bad Request."""
        large_code = "x = 1\n" * 15000
        response = self.client.post("/scan/static", json={"code": large_code})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
