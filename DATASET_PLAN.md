# VulnBERT: Vulnerability Dataset Engineering & Execution Plan

> **Authoritative Audit Reference:**
> For the comprehensive, empirical audit of dataset licenses, label noise, language distributions, and repository metadata, see **[docs/DATASET_AUDIT.md](docs/DATASET_AUDIT.md)**.

---

## 1. Objective

This document defines the actionable, step-by-step engineering plan for constructing VulnBERT's dataset pipeline. The pipeline transforms raw upstream vulnerability databases into clean, deduplicated, and repository-disjoint partitions (`data/train/`, `data/validation/`, `data/test/`) formatted for PyTorch and Hugging Face `datasets`.

---

## 2. Strategic Dataset Decisions (Summary of Audit Findings)

Based on our empirical audit in `docs/DATASET_AUDIT.md`:
1. **Primary Language:** **Python**.
2. **Primary Real-World Corpus:** **CVEFixes (Python subset)**.
   * *Justification:* DiverseVul, Devign, and Big-Vul contain **zero Python code** (100% C/C++). CVEFixes is the only verified open corpus providing function-level real-world Python CVE fixing commits with full repository metadata and MITRE CWE mappings.
3. **Secondary Synthetic Control Suite:** **NIST SARD Python suite (Juliet-style synthetic pairs)**.
   * *Justification:* Kept strictly isolated in `data/test/synthetic_control/` to benchmark deterministic AST/static analysis rules without contaminating the statistical distribution of CodeBERT training data.
4. **C/C++ Datasets:** Cataloged for Phase 19 multi-language extension.

---

## 3. The 10-Step Dataset Processing Pipeline

```mermaid
flowchart TD
    Upstream[(Raw Upstream: CVEFixes SQLite)] --> Step1[1. Ingestion into data/raw/]
    Step1 --> Step2[2. Python Language Filtering]
    Step2 --> Step3[3. AST Syntax Validation - ast.parse]
    Step3 --> Step4[4. Exact Deduplication - SHA-256]
    Step4 --> Step5[5. Near-Duplicate Analysis - MinHash / LSH]
    Step5 --> Step6[6. CWE Taxonomy & Label Normalization]
    Step6 --> Step7[7. Atomic Pair Binding - Vulnerable + Fixed]
    Step7 --> Step8[8. Repository-Disjoint Partitioning]
    Step8 --> Step9[9. EDA & Summary Statistics Generation]
    Step9 --> Step10[10. Manifest Generation & Parquet Export]

    Step8 --> SplitTrain[data/train: 70% Repos]
    Step8 --> SplitVal[data/validation: 15% Repos]
    Step8 --> SplitTest[data/test: 15% Repos]
```

### Detailed Pipeline Stages:

1. **Stage 1: Raw Ingestion (`data/raw/`)**
   * Download pristine upstream database (`cvefixes_v1.0.7.db`).
   * Calculate and record cryptographic SHA-256 checksum in `data/raw/CHECKSUMS.txt`.
   * **Rule:** Pristine raw files are treated as read-only and never modified in-place.

2. **Stage 2: Language Filtering**
   * Query `method_change` and `file_change` tables specifically filtering for `programming_language = 'Python'` or `.py` file extensions.

3. **Stage 3: AST Syntax Validation & Cleaning**
   * Parse every function candidate through Python's native `ast.parse()`.
   * Strip git diff prefix markers (`+`, `-`) from patch extractions.
   * Reject truncated functions, incomplete snippets, or non-Python code.
   * Log rejected snippets to `data/processed/quarantine_invalid_syntax.jsonl`.

4. **Stage 4: Exact Deduplication (SHA-256)**
   * Normalize whitespace (standardize line breaks, strip trailing whitespace).
   * Hash normalized code using `hashlib.sha256()`.
   * Prune identical duplicate functions, keeping the first valid instance with its metadata.

5. **Stage 5: Near-Duplicate Detection (MinHash + LSH)**
   * Generate 3-gram character/token shingles.
   * Compute 128 MinHash permutations per sample.
   * Cluster with Locality-Sensitive Hashing (LSH) using an investigational threshold of Jaccard similarity $\theta \ge 0.80$.
   * Audit clusters to eliminate boilerplate copy-paste functions across repositories.

6. **Stage 6: Label & CWE Normalization**
   * Map upstream CWE strings into VulnBERT's normalized format (`CWE-89`, `CWE-79`, `CWE-78`, `CWE-22`, `CWE-798`).
   * Map uncataloged CWEs to `OTHER_VULNERABILITY` or filter for target multi-class sets.
   * Assign binary ground truth: `is_vulnerable = True` (pre-patch) vs. `is_vulnerable = False` (post-patch / clean).

7. **Stage 7: Atomic Pair Binding**
   * Link pre-patch and post-patch functions via `paired_sample_id`.
   * Enforce constraint: Paired functions must always remain within the exact same split to prevent train/test contamination.

8. **Stage 8: Repository-Disjoint Splitting**
   * Extract distinct `repository_id` / `repo_url` values.
   * Perform stratified project-level split:
     * **Train Set (70% of repositories)**
     * **Validation Set (15% of repositories)**
     * **Test Set (15% of repositories)**
   * Formally verify that no repository appears in more than one partition.

9. **Stage 9: Exploratory Data Analysis (EDA) & Reporting**
   * Compute comprehensive dataset statistics: total samples, unique repositories, class balance, lines-of-code distributions, and CWE frequencies.
   * Output report: `data/processed/summary_statistics.json`.

10. **Stage 10: Manifest & Serialization**
    * Serialize partitions into Parquet / JSON Lines (`data/train/dataset.parquet`, etc.).
    * Generate immutable reproducibility manifest: `data/processed/manifest.json`.

---

## 4. Anti-Leakage Checklist

Before any model training begins in Phase 3 or Phase 4, the dataset must pass this automated verification checklist:

- [ ] $\text{Repos}(\text{Train}) \cap \text{Repos}(\text{Val}) = \emptyset$
- [ ] $\text{Repos}(\text{Train}) \cap \text{Repos}(\text{Test}) = \emptyset$
- [ ] $\text{Repos}(\text{Val}) \cap \text{Repos}(\text{Test}) = \emptyset$
- [ ] Zero exact SHA-256 duplicate code strings across any split boundary.
- [ ] All paired samples (`paired_sample_id`) share identical split assignments.
- [ ] 100% of samples pass `ast.parse()` without syntax errors.
- [ ] Synthetic control samples quarantined strictly in `data/test/synthetic_control/`.
