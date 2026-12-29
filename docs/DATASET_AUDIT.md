# VulnBERT Dataset Audit & Suitability Investigation

## 1. Objective

The objective of this audit is to conduct an evidence-based, empirical investigation into publicly available software vulnerability datasets. Prior research in AI-driven vulnerability detection has revealed widespread methodological flaws: up to 80% of reported model performance in literature is an artifact of **data leakage**, duplicate code memorization, and noisy commit labels (*Chakraborty et al., TSE 2021; Croft et al., TSE 2022*).

This document evaluates candidate vulnerability datasets against VulnBERT's operational requirements, audits their licensing, label provenance, programming language distribution, and MITRE CWE coverage, establishes anti-leakage safeguards, and formulates a defensible acquisition strategy.

---

## 2. Dataset Requirements

To support genuine, generalizable machine learning and static analysis evaluation, any candidate dataset adopted by VulnBERT must satisfy the following core criteria:

1. **Language Compatibility:** Must contain usable, syntactically valid source code for our primary target language (**Python**).
2. **Granularity:** Must provide function-level or method-level granularity where both the vulnerable source and execution sink can be isolated.
3. **Provenance & Ground Truth:** Must document the origin of vulnerability labels (e.g., official NVD CVE records, verified security advisories, or expert manual review) rather than automated keyword guessing.
4. **Repository & Project Metadata:** Must preserve repository URLs, project identifiers, or commit hashes to enable strict **repository-disjoint splitting**.
5. **Taxonomy Alignment:** Must map to standard MITRE Common Weakness Enumeration (CWE) identifiers, specifically covering our initial Phase 1 scope:
   * CWE-89 (SQL Injection)
   * CWE-79 (Cross-Site Scripting)
   * CWE-78 (OS Command Injection)
   * CWE-22 (Path Traversal)
   * CWE-798 (Use of Hard-coded Credentials)
6. **Binary Classification Readiness:** Must provide clear, verifiable negative samples (safe/fixed code) to support the primary binary task (`SAFE` vs. `VULNERABLE`).
7. **License Integrity:** Must allow defensive academic/open-source research and redistribution under clear terms.

---

## 3. Candidate Datasets

We investigated five prominent vulnerability corpora widely cited in academic software engineering literature:

### 3.1 CVEFixes
* **Source:** National Vulnerability Database (NVD) CVE records mapped to fixing commits across open-source version control systems (GitHub, GitLab, Bitbucket).
* **Official Publication:** Bhandari et al., *"CVEfixes: A Comprehensive Dataset of Security Fixes and Vulnerabilities"*, MSR 2021.
* **Official Repository:** `https://github.com/secureIT-project/CVEfixes` (Zenodo archive DOI: 10.5281/zenodo.4293903).
* **License:** Creative Commons Attribution 4.0 International (CC-BY-4.0).
* **Languages:** Multi-language (**Python**, C, C++, Java, PHP, JavaScript, Go, Ruby).
* **Granularity:** Multi-level: repository, commit, file change, and method change (`before_change` vs. `after_change`).
* **Format:** Relational SQLite database (`cvefixes.db`) containing interconnected tables: `cve`, `fixes`, `commits`, `repository`, `file_change`, and `method_change`.
* **Total Samples:** ~5,495 CVE records, ~18,000 fixing commits across ~1,754 repositories.
* **Python Samples:** Verified present in substantial numbers across Python web and systems repositories; exact verified Python count to be computed during raw ingestion.
* **Suitability:** **Leading candidate for VulnBERT's primary Python track.**

### 3.2 DiverseVul
* **Source:** Security commits scraped from 797 open-source repositories from 1991 to 2023, cross-referenced with security advisories.
* **Official Publication:** Chen et al., *"DiverseVul: A New Vulnerable Source Code Dataset for Deep Learning"*, IEEE S&P (Oakland) 2023.
* **Official Repository:** `https://github.com/wagner-group/DiverseVul`.
* **License:** Open Academic / Permissive research license (scripts MIT / Apache-2.0).
* **Languages:** **C and C++ exclusively.**
* **Granularity:** Function-level (~330,492 functions: 18,945 vulnerable, 311,547 safe).
* **Format:** JSON lines (`diversevul_2023.json`).
* **Python Samples:** **0 (Zero Python samples).**
* **Suitability:** Incompatible with VulnBERT's initial Python implementation. High-value candidate for future C/C++ memory-safety extension (Phase 19).

### 3.3 Devign
* **Source:** Commits from 4 massive open-source C/C++ projects: Linux Kernel, QEMU, Wireshark, FFmpeg.
* **Official Publication:** Zhou et al., *"Devign: Effective Vulnerability Identification using Graph Neural Networks"*, NeurIPS 2019.
* **Official Repository:** Publicly distributed benchmark files.
* **License:** Non-commercial / Research use only.
* **Languages:** **C and C++ exclusively.**
* **Granularity:** Function-level (~27,318 functions, ~45% vulnerable).
* **Python Samples:** **0 (Zero Python samples).**
* **Known Limitations:** Restricted to only 4 projects. Models trained on Devign suffer severe project memorization and fail to generalize across different codebases.
* **Suitability:** Incompatible with Python focus.

### 3.4 Big-Vul / MSR 2020
* **Source:** CVE fixes from 348 C/C++ GitHub repositories (2002–2019).
* **Official Publication:** Fan et al., *"A C/C++ Code Vulnerability Dataset with Code Changes and CVE Summaries"*, MSR 2020.
* **License:** MIT License.
* **Languages:** **C and C++ exclusively.**
* **Granularity:** Function-level and line-level diffs (~188k functions, ~10.9k vulnerable).
* **Python Samples:** **0 (Zero Python samples).**
* **Known Limitations:** Substantial label boundary noise (~30% inaccurate vulnerability boundaries as documented by Croft et al., TSE 2022).
* **Suitability:** Incompatible with Python focus.

### 3.5 Juliet Test Suite (NIST SAMATE / SARD)
* **Source:** National Institute of Standards and Technology (NIST) Software Assurance Reference Dataset (SARD).
* **Official Repository:** `https://samate.nist.gov/SARD/`
* **License:** **Public Domain** (U.S. Government work, 17 U.S.C. § 105).
* **Languages:** C/C++, Java, and a curated subset of synthetic Python test cases (OWASP Benchmark, SARD Python test suite).
* **Granularity:** Function-level and file-level test cases with explicitly designated `_bad` (vulnerable) and `_good` (safe) functions.
* **Ground Truth:** 100% deterministic ground truth; exact CWE labels.
* **Python Samples:** Verified available via NIST SARD Python test suite (covers CWE-89, CWE-78, CWE-22, CWE-79).
* **Known Limitations:** Synthetic syntax, artificial variable naming (`data = badSource()`), lacks real-world code complexity. Models trained solely on synthetic suites overfit to synthetic templates.
* **Suitability:** **Strongly recommended as a secondary validation, control, and regression test set.**

---

## 4. License and Provenance Audit

When engineering machine learning datasets for source code, three distinct legal and intellectual property layers must be distinguished:

```
[ Dataset Metadata License ]   !=   [ Source Code License ]   !=   [ Model Weight License ]
 (e.g., CC-BY-4.0 / MIT)            (e.g., GPL, Apache, BSD)          (e.g., Apache 2.0)
```

1. **Dataset Metadata License:** Governs the curation, schema, and relational mapping (e.g., CVEFixes is CC-BY-4.0; NIST SARD is Public Domain).
2. **Underlying Source Code License:** The original code snippets originate from diverse open-source repositories and carry their respective repository licenses (Apache, MIT, BSD, GPL, LGPL).
   * *Compliance Safeguard:* Source code used for static analysis and machine learning training constitutes nominative fair use / research indexing under standard academic norms. However, any redistribution of raw code in public datasets must preserve original repository and author attributions.
3. **Model Weights License:** Models trained on code embeddings (VulnBERT) will be released under **Apache-2.0**.

---

## 5. Label Audit: What Does "Vulnerable" Actually Mean?

A critical source of error in code ML is the conflation of different labeling definitions. Across candidate datasets, "vulnerable" has radically different semantics:

| Dataset | Vulnerable Label Definition | Safe Label Definition | Granularity | Label Noise Risk |
| :--- | :--- | :--- | :--- | :--- |
| **CVEFixes** | Pre-patch version of a function modified by a security commit linked to an NVD CVE. | Post-patch version of the same function, or unpatched peer functions. | Method / Function | Low-to-Medium (Code modified in a security commit may include non-security cleanup). |
| **DiverseVul** | Function deleted or modified in a security-relevant commit. | Function after fix, or randomly sampled non-vulnerable functions. | Function | Medium (Substantially cleaned via commit message filtering). |
| **Big-Vul** | Function touched by CVE commit. | Function after patch. | Function | **High** (~30% of touched functions are refactoring, not vulnerable). |
| **Devign** | Manually verified vulnerable function by security experts. | Manually verified safe function. | Function | Low (Manual review), but very small project diversity. |
| **Juliet / SARD**| Explicitly constructed vulnerable function (`_bad`). | Explicitly constructed safe function (`_good`). | Function | **Zero noise (Synthetic ground truth).** |

### VulnBERT Label Invariant:
* In VulnBERT, **`VULNERABLE` (1)** means: *A discrete source code function that contains a proven or authoritatively documented vulnerability prior to security patch application.*
* **`SAFE` (0)** means: *A discrete source code function that performs equivalent or legitimate functionality without the security flaw, or the remediated version of the function.*
* For multi-class classification, samples will only receive a specific category label (`SQL_INJECTION`, `COMMAND_INJECTION`, etc.) if the upstream CVE record or NIST manifest explicitly maps to the corresponding CWE identifier.

---

## 6. Language Audit: Python-First Assessment

VulnBERT's Tri-Engine architecture pairs CodeBERT with native AST parsing (`ast.parse()`, `tree-sitter`) and static analysis tailored initially to **Python**.

| Candidate Dataset | Python Functions | Python CVEs | Source Available | Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **CVEFixes** | **Yes** (Present across Python repos) | Yes | Direct in SQLite DB | **Compatible.** Primary source for real-world Python vulnerabilities. |
| **DiverseVul** | **None** (0) | None | N/A | **Incompatible** for Python prototype. |
| **Devign** | **None** (0) | None | N/A | **Incompatible** for Python prototype. |
| **Big-Vul** | **None** (0) | None | N/A | **Incompatible** for Python prototype. |
| **Juliet / SARD** | **Yes** (SARD Python suites) | Synthetic | Direct files | **Compatible.** Primary source for synthetic control and regression tests. |

---

## 7. CWE Coverage Matrix

Comparing verified dataset taxonomy against VulnBERT's Phase 1 target CWEs:

| Dataset | CWE-89 (SQLi) | CWE-79 (XSS) | CWE-78 (Cmd Inj) | CWE-22 (Path Trav) | CWE-798 (Hardcoded Cred) | Python Usability |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CVEFixes** | **Yes** | **Yes** | **Yes** | **Yes** | **Partial** (Credentials often in configs/scanned via git) | **High** |
| **DiverseVul** | Yes | Yes | Yes | Yes | Partial | **None (C/C++ only)** |
| **Devign** | **No** (Binary only) | **No** | **No** | **No** | **No** | **None (C/C++ only)** |
| **Big-Vul** | Yes | Yes | Yes | Yes | Unknown | **None (C/C++ only)** |
| **Juliet / SARD** | **Yes** | **Yes** | **Yes** | **Yes** | **Partial** | **High (Synthetic)** |

*Legend: `Yes` = Explicitly labeled and present; `No` = Not available; `Partial` = Present in subsets or related weakness IDs; `Unknown` = Unverified.*

---

## 8. Repository & Project Metadata for Disjoint Splitting

To eliminate data leakage, samples must be grouped by project/repository origin so that no single repository has code in both training and testing sets.

| Dataset | Repository URL | Repository ID | Commit SHA | File Path | Split Feasibility |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CVEFixes** | **Yes** (`repo_url`) | **Yes** (`repo_name`) | **Yes** (`hash`) | **Yes** (`file_path`) | **Excellent.** Enables pure repository-disjoint partitioning. |
| **DiverseVul** | Yes (`project`) | Yes | Yes (`commit_id`) | Unknown | Good (for C/C++). |
| **Devign** | No (Only 4 projects) | Yes (4 projects) | Yes | No | **Unusable for disjoint splits** (Only 4 repos total). |
| **Big-Vul** | Yes | Yes (348 repos) | Yes | Yes | Moderate (for C/C++). |
| **Juliet / SARD** | N/A (Synthetic) | N/A (Test case ID) | N/A | Yes | Group by NIST Test Case Suite ID. |

---

## 9. Data Leakage Audit & Mitigation Protocol

We identify five distinct leakage vectors that must be actively neutralized:

```
                       Potential Data Leakage Vectors
                                    │
    ┌──────────────┬────────────────┼────────────────┬──────────────┐
    ▼              ▼                ▼                ▼              ▼
[ Repository ]  [ Exact Clones ] [ Near Clones ]  [ Paired Diff ] [ Temporal ]
Different      Identical        Modified var     Before/After   Future CVEs
files from     functions copied  names or dead    patch in same   tested on
same project   across repos     code (Jaccard)   train/test set  past models
```

1. **Repository Leakage:**
   * *Problem:* A model tested on functions from Project $X$ when trained on other functions from Project $X$ memorizes coding style, naming conventions, and domain vocabulary rather than vulnerability semantics.
   * *Mitigation:* **Strict Repository-Disjoint Splitting.** The partition constraint is:
     $$\text{Projects}(\text{Train}) \cap \text{Projects}(\text{Validation}) \cap \text{Projects}(\text{Test}) = \emptyset$$
2. **Exact Duplicate Leakage:**
   * *Problem:* Identical utility functions copied across different repositories appear in both train and test.
   * *Mitigation:* SHA-256 content hashing across the unified corpus prior to splitting.
3. **Near-Duplicate Code Leakage:**
   * *Problem:* Code snippets that differ only by whitespace, renamed variables, or comments evade exact deduplication.
   * *Mitigation:* MinHash + Locality-Sensitive Hashing (LSH) with an investigational threshold of Jaccard similarity $\theta \ge 0.80$. Samples flagged as near-duplicates are manually or rule-audited to preserve legitimate distinct variants while removing clones.
4. **Vulnerable/Fixed Pair Leakage:**
   * *Problem:* CVE datasets provide the vulnerable function (pre-patch) and the fixed function (post-patch). If the vulnerable version is placed in `train` and the fixed version in `test`, the model achieves deceptively high test scores because it has already seen 95% of the function's syntax.
   * *Mitigation:* **Atomic Pair Partitioning.** If a fixed/patched counterpart is retained as a safe sample, it **must** remain in the exact same partition (`train`, `val`, or `test`) as its vulnerable predecessor.
5. **Temporal Leakage:**
   * *Problem:* Commits from 2023 used in training while testing on 2018 commits.
   * *Mitigation:* Order repository splits chronologically where CVE dates permit.

---

## 10. Synthetic Dataset Strategy (Juliet / SARD)

### Clear Separation of Concerns:
* **Anti-Pattern:** Merging synthetic NIST test cases directly into the real-world training set. Synthetic test cases feature repetitive templates (`good1()`, `bad()`, `data = badSource()`). A neural network will rapidly exploit these synthetic artifacts to achieve 99% accuracy on synthetic data while failing completely on messy production code.
* **VulnBERT Policy:**
  1. Synthetic NIST SARD Python samples will **not** be blended into the primary CodeBERT training set.
  2. Synthetic samples are quarantined into a dedicated **Control & Regression Test Suite** (`data/test/synthetic_control/`).
  3. This control suite serves to verify deterministic static analysis rules, validate AST visitors, and benchmark model sensitivity on unambiguous ground truth.

---

## 11. Python-First Suitability Analysis

Our deep inspection reveals a definitive result:
* **DiverseVul, Devign, and Big-Vul** are strictly C/C++ datasets. They contain **zero Python code** and cannot be used to train a Python model.
* **CVEFixes** is the **sole major public vulnerability corpus** that pairs real-world GitHub CVE fixing commits with function-level Python code, multi-CWE tags, and repository metadata.
* Therefore, the primary data acquisition target for VulnBERT Phase 2 must be **CVEFixes (Python subset)**.

---

## 12. Candidate Dataset Comparison Matrix

| Evaluation Dimension | CVEFixes | DiverseVul | Devign | Big-Vul | Juliet / SARD |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Python Code Available** | **Yes** | No (0%) | No (0%) | No (0%) | **Yes (Synthetic)** |
| **Real-World Code** | **Yes** | Yes | Yes | Yes | No (Synthetic) |
| **Target CWE Coverage** | **High** (CWE-89, 79, 78, 22) | High | None (Binary) | High | **Complete (118 CWEs)** |
| **Repo-Disjoint Capable** | **Yes** (1,754 repos) | Yes (797 repos) | No (4 repos) | Yes (348 repos) | N/A (Group by suite) |
| **Ground Truth Quality** | NVD CVEs | Advisories/CVEs | Manual Review | CVEs (Noisy) | **100% Deterministic** |
| **License Compatibility** | CC-BY-4.0 | Open / MIT | Research Only | MIT | **Public Domain** |
| **VulnBERT Role** | **Primary Training & Evaluation** | Future C/C++ Track | Excluded | Future C/C++ Track | **Control & Regression Suite** |

---

## 13. Proposed Normalized Internal Schema

To decouple data consumption from raw upstream database structures, all ingested samples will be normalized into the following internal schema:

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "VulnBERTSample",
  "type": "object",
  "required": [
    "sample_id",
    "dataset_source",
    "language",
    "code",
    "is_vulnerable",
    "cwe_id",
    "vulnerability_category"
  ],
  "properties": {
    "sample_id": {
      "type": "string",
      "description": "Unique UUIDv4 identifier for the sample"
    },
    "dataset_source": {
      "type": "string",
      "enum": ["cvefixes", "nist_sard", "curated_verification"]
    },
    "repository_id": {
      "type": ["string", "null"],
      "description": "Repository identifier for disjoint partitioning"
    },
    "repository_url": {
      "type": ["string", "null"],
      "description": "Upstream source repository URL"
    },
    "commit_hash": {
      "type": ["string", "null"],
      "description": "Git commit SHA"
    },
    "file_path": {
      "type": ["string", "null"],
      "description": "Relative file path within repository"
    },
    "function_name": {
      "type": ["string", "null"],
      "description": "Extracted function or method name"
    },
    "language": {
      "type": "string",
      "enum": ["python"]
    },
    "code": {
      "type": "string",
      "description": "Pristine function source code"
    },
    "code_hash_sha256": {
      "type": "string",
      "description": "SHA-256 hash of normalized code for exact deduplication"
    },
    "is_vulnerable": {
      "type": "boolean",
      "description": "Ground truth binary label"
    },
    "vulnerability_category": {
      "type": "string",
      "enum": [
        "SQL_INJECTION",
        "CROSS_SITE_SCRIPTING",
        "COMMAND_INJECTION",
        "PATH_TRAVERSAL",
        "HARDCODED_CREDENTIALS",
        "SAFE",
        "OTHER_VULNERABILITY"
      ]
    },
    "cwe_id": {
      "type": ["string", "null"],
      "description": "Normalized MITRE CWE ID (e.g. CWE-89)"
    },
    "cve_id": {
      "type": ["string", "null"],
      "description": "Associated NVD CVE ID (e.g. CVE-2021-29471)"
    },
    "source_type": {
      "type": "string",
      "enum": ["real_world_cve", "synthetic_control", "manual_audit"]
    },
    "paired_sample_id": {
      "type": ["string", "null"],
      "description": "UUID of corresponding pre/post patch sample to enforce atomic co-splitting"
    },
    "split": {
      "type": ["string", "null"],
      "enum": ["train", "validation", "test", "synthetic_control", null]
    }
  }
}
```

---

## 14. Reproducibility Manifest Specification

Every processed dataset release will be accompanied by an immutable manifest in `data/processed/manifest.json`:

```json
{
  "manifest_version": "1.0.0",
  "generated_at": "YYYY-MM-DDTHH:MM:SSZ",
  "dataset_pipeline_version": "0.2.0",
  "sources": [
    {
      "name": "CVEFixes",
      "version": "1.0.7",
      "source_url": "https://github.com/secureIT-project/CVEfixes",
      "raw_file": "data/raw/cvefixes_v1.0.7.db",
      "sha256_checksum": "PENDING_VERIFICATION"
    }
  ],
  "filtering_criteria": {
    "language": "python",
    "syntax_validation": "ast.parse() == OK",
    "min_loc": 3,
    "max_loc": 500
  },
  "deduplication": {
    "exact_dedup_algorithm": "sha256",
    "near_dedup_algorithm": "minhash_lsh",
    "jaccard_threshold": 0.80
  },
  "partition_metrics": {
    "total_samples": 0,
    "unique_repositories": 0,
    "train_samples": 0,
    "validation_samples": 0,
    "test_samples": 0,
    "synthetic_control_samples": 0,
    "class_distribution": {
      "SAFE": 0,
      "VULNERABLE": 0
    }
  }
}
```

---

## 15. Python Syntax Validation Protocol

All candidate code snippets will pass through a mandatory Python AST quality filter:

```python
import ast


def validate_python_code(code_str: str) -> bool:
    """Validate that code snippet constitutes syntactically valid Python.

    Rejects truncated fragments, diff remnants (+/- markers), and non-Python content.
    """
    if not code_str or not code_str.strip():
        return False
    try:
        ast.parse(code_str)
        return True
    except (SyntaxError, ValueError, TypeError):
        return False
```

Snippets failing syntax parsing will be quarantined into `data/processed/quarantine_invalid_syntax.jsonl` with error logs rather than silently discarded.

---

## 16. Proposed Dataset Strategy & Acquisition Decision

### 16.1 Decision Summary
1. **Primary Real-World Track:** Acquire and filter the **Python subset of CVEFixes**.
   * *Rationale:* It is the only verified open corpus providing real-world CVE-fixing Python commits with function granularity, repository metadata for disjoint splitting, and official CWE mappings.
2. **Secondary Synthetic Control Track:** Acquire the **NIST SARD Python suite**.
   * *Rationale:* Quarantined strictly into `data/test/synthetic_control/` to serve as a zero-noise control benchmark for AST and static analysis verification without contaminating ML training.
3. **C/C++ Datasets (DiverseVul, Big-Vul, Devign):** Documented and cataloged, but **deferred** to Phase 19.

### 16.2 Open Questions for Raw Inspection
* Exact count of valid Python methods inside `cvefixes.db` (to be determined during the acquisition step).
* Imbalance ratio between safe and vulnerable Python samples in CVEFixes.
* Proportion of Python CVEs that directly map to our target CWE-89, CWE-79, CWE-78, CWE-22, and CWE-798.
