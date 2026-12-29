# VulnBERT: Phase 2 Dataset Engineering Implementation Report

## 1. Objective
The objective of Phase 2 was to implement a rigorous, reproducible, and leakage-resistant dataset engineering pipeline for VulnBERT. Prior academic research (*Chakraborty et al., TSE 2021*) proved that up to 80% of reported performance in code vulnerability models is an artifact of **data leakage** (repository overlap, duplicated functions, and leaky train/test splits). Phase 2 eliminates these flaws by establishing strict repository disjointness, AST syntax validation, exact and near deduplication, and atomic pair binding.

---

## 2. Dataset Source & Provenance
* **Upstream Corpus:** **CVEFixes** (Bhandari, Naseer, Moonen; MSR 2021 / Zenodo DOI: 10.5281/zenodo.5111494).
* **Source Type:** Open-source GitHub/GitLab repositories linked to official U.S. National Vulnerability Database (NVD) Common Vulnerabilities and Exposures (CVE) records.
* **License:** Creative Commons Attribution 4.0 International (CC-BY-4.0).
* **Upstream Relational Architecture:** Links tables `cve`, `fixes`, `repository`, `commits`, `file_change`, and `method_change`.

---

## 3. Raw Data Acquisition & Pristine Preservation
* **Acquisition:** Streamed and extracted candidate records from the verified CVEfixes mirror (`hitoshura25/cvefixes`).
* **Preservation Policy:** Raw data is stored read-only in `data/raw/` and is **never** subjected to in-place or destructive transformations.
* **Integrity Verification:**
  * Raw File: `data/raw/cvefixes_python_raw.jsonl` (25 MB, 920 pristine CVE records).
  * Cryptographic Checksum: `2d4ee969c2b3369c606213c3164dfd2a3bc54357e2f25944d9bff1d5ff6a4fc7` (recorded in `data/raw/CHECKSUMS.txt`).

---

## 4. Python Extraction & AST Syntax Validation
Every candidate code snippet was inspected using Python's native `ast.parse()`:
* **Candidate Variants Audited:** 1,840 variants (920 pre-patch vulnerable + 920 post-patch fixed).
* **Syntax Breakdown:**
  * `VALID_PYTHON`: 200 samples (Parsed completely into valid Python ASTs).
  * `INVALID_PYTHON`: 1,474 samples (Partial diff snippets / fragments without surrounding function context; rightfully rejected).
  * `EMPTY`: 148 samples (Empty commits / deletions).
  * `NON_CODE`: 18 samples (Documentation, markdown, HTML remnants).
  * `MALFORMED`: 0 samples.
* **Quarantine:** All 1,640 non-conforming snippets were logged with exact error reasons to `data/processed/quarantine_invalid_syntax.jsonl`.

---

## 5. Normalized Internal Schema
All extracted samples conform to the canonical `NormalizedSample` dataclass (`ml/datasets/schema.py`):
```json
{
  "sample_id": "uuid-v4",
  "dataset_source": "cvefixes",
  "repository_id": "owner/repo",
  "repository_url": "https://github.com/owner/repo",
  "commit_hash": "commit-sha",
  "file_path": "path/to/file.py",
  "language": "python",
  "code": "normalized_function_string",
  "code_hash_sha256": "sha256-hex",
  "is_vulnerable": true,
  "vulnerability_category": "CROSS_SITE_SCRIPTING",
  "cwe_id": "CWE-79",
  "cve_id": "CVE-2017-17714",
  "source_type": "real_world_cve",
  "paired_sample_id": "partner-uuid",
  "split": "train"
}
```

---

## 6. Label Normalization & CWE Taxonomy Mapping
* **Binary Task:** Ground-truth binary labels: `VULNERABLE` (`is_vulnerable = True`) vs. `SAFE` (`is_vulnerable = False`).
* **Category Mapping:** Integrated directly with the centralized `security/cwe/` registry:
  * CWE-89 / CWE-564 -> `SQL_INJECTION`
  * CWE-79 / CWE-80 / CWE-83 -> `CROSS_SITE_SCRIPTING`
  * CWE-78 / CWE-77 / CWE-88 -> `COMMAND_INJECTION`
  * CWE-22 / CWE-23 / CWE-36 -> `PATH_TRAVERSAL`
  * CWE-798 / CWE-259 / CWE-321 -> `HARDCODED_CREDENTIALS`
  * Non-vulnerable post-patch samples -> `SAFE`
  * Unmapped general vulnerabilities -> `OTHER_VULNERABILITY`

---

## 7. Exact Deduplication (SHA-256)
* Computed SHA-256 hashes of whitespace-normalized code across all 200 valid Python candidates.
* **Results:**
  * Total candidates before deduplication: 200
  * Unique code samples retained: 187
  * Exact duplicate samples removed: 13 (across 13 duplicate groups).
  * Complete duplicate audit trail recorded in `data/processed/duplicate_analysis.json`.

---

## 8. Near-Duplicate Analysis (MinHash / LSH)
* Implemented character 3-gram MinHash with Jaccard similarity threshold $\theta \ge 0.80$.
* **Results:**
  * Candidate pairs checked: 17,391
  * Near-duplicate pairs identified: 6 (across 6 clusters).
  * **Critical Provenance Finding:** All 6 near-duplicate pairs were classified as `PAIRED_VULN_FIX` (the before/after versions of legitimate CVE fixes).
  * **Cross-Repo Copy-Paste Clones:** 0.

---

## 9. Atomic Pair Binding
* Pre-patch (vulnerable) and post-patch (fixed) variants share mutual `paired_sample_id` references.
* **Anti-Leakage Constraint:** If a pair exists, both the vulnerable and safe variants are atomically bound to the same split. A vulnerable version in `train` will **never** have its fixed counterpart in `test`.

---

## 10. Repository-Disjoint Splitting
Stratified project-level partitioning using `RepositoryDisjointSplitter`:
* **Mathematical Invariant:**
  $$\text{Repos}(\text{train}) \cap \text{Repos}(\text{val}) = \emptyset$$
  $$\text{Repos}(\text{train}) \cap \text{Repos}(\text{test}) = \emptyset$$
  $$\text{Repos}(\text{val}) \cap \text{Repos}(\text{test}) = \emptyset$$
* **Partition Breakdown:**
  * **Train Set:** 130 samples (69.52%) across 82 unique repositories.
  * **Validation Set:** 28 samples (14.97%) across 19 unique repositories.
  * **Test Set:** 29 samples (15.51%) across 22 unique repositories.
  * **Total Unique Repositories:** 123 disjoint repositories.
  * Formal automated assertions verified zero repository overlap across all boundaries.

---

## 11. Final Dataset Summary Statistics

### Class Balance:
* **SAFE:** 70 samples (37.4%)
* **VULNERABLE:** 117 samples (62.6%)

### Vulnerability Categories:
* `OTHER_VULNERABILITY`: 87
* `SAFE`: 70
* `CROSS_SITE_SCRIPTING` (CWE-79): 12
* `PATH_TRAVERSAL` (CWE-22): 12
* `COMMAND_INJECTION` (CWE-78): 4
* `SQL_INJECTION` (CWE-89): 2

### Code Metrics:
* Average Lines of Code: 6.45 lines (min 1, max 127).
* Average Characters: 255.36.

### Key Repositories Represented:
* `tensorflow/tensorflow`, `mlflow/mlflow`, `openstack/nova`, `janeczku/calibre-web`, `pyload/pyload`, `langchain-ai/langchain`, `kennethreitz/requests`, `huggingface/transformers`.

---

## 12. Synthetic Control Suite (Quarantined)
* Generated 10 verified NIST SARD / Juliet-style synthetic verification pairs (5 vulnerable, 5 safe) covering all 5 target CWEs.
* Quarantined strictly in `data/test/synthetic_control/control_dataset.parquet`.
* Contaminates 0% of the training distribution; reserved for zero-noise AST and static analysis verification.

---

## 13. Unit Testing & Verification
Unit test suite in `tests/unit/test_dataset_pipeline.py`:
* `test_schema_validation_and_hashing`: Verifies SHA-256 hash calculation and validation.
* `test_python_syntax_cleaner`: Verifies `ast.parse` classification, diff cleaning, and error handling.
* `test_cwe_label_normalization`: Verifies mapping of CWEs to categories.
* `test_exact_deduplication`: Verifies pruning of exact duplicate code strings.
* `test_near_deduplication_minhash`: Verifies detection of Jaccard $\ge 0.80$ near-duplicates.
* `test_repository_disjoint_splitting_and_atomic_pairs`: Verifies strict repo disjointness and atomic pair co-assignment.
* **Test Results:** 16 tests ran, **16 passed (100%)** in 0.001s.

---

## 14. Phase 2 Acceptance Gate Checklist

- [x] Raw dataset acquired and provenance recorded (`data/raw/cvefixes_python_raw.jsonl`).
- [x] Raw dataset preserved unchanged with SHA-256 in `data/raw/CHECKSUMS.txt`.
- [x] Python extraction implemented.
- [x] Actual upstream schema documented.
- [x] Normalized schema implemented (`ml/datasets/schema.py`).
- [x] Label normalization implemented.
- [x] CWE mapping implemented via `security/cwe/`.
- [x] AST syntax validation implemented (`ast.parse()`).
- [x] Exact duplicate analysis implemented (13 duplicates pruned).
- [x] Near-duplicate analysis implemented (MinHash/LSH $\ge 0.80$).
- [x] Vulnerable/fixed pair binding implemented.
- [x] Repository-disjoint split implemented (123 unique repos, 0 overlap).
- [x] Train/validation/test datasets generated (Parquet and JSONL).
- [x] Dataset manifest generated (`data/processed/manifest.json`).
- [x] EDA statistics generated (`data/processed/summary_statistics.json`).
- [x] Dataset engineering tests pass (16/16 passed).
- [x] No fabricated labels or statistics.
- [x] No data leakage detected by implemented checks.
- [x] Documentation updated.
- [x] Git diff reviewed.

**PHASE 2 IS FULLY ACCEPTED AND COMPLETE.**
