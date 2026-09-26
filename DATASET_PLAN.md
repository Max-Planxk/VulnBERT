# VulnBERT: Vulnerability Dataset Investigation & Engineering Plan

## 1. Objective

The objective of this document is to evaluate publicly available source code vulnerability datasets, analyze their methodological strengths and weaknesses, assess their susceptibility to data leakage and label noise, and define a rigorous data engineering pipeline for training VulnBERT.

---

## 2. Comparative Evaluation of Candidate Datasets

| Dataset | Primary Language(s) | Granularity | Sample Size | Ground Truth Source | License | Strengths | Critical Weaknesses & Risks |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Devign** *(Zhou et al., 2019)* | C / C++ | Function-level | ~27,318 functions (45% vuln) | Manual labeling by security experts on QEMU, FFmpeg, Wireshark, Linux | Research Use Only (CC-BY-4.0) | High quality of manual review, widely cited academic benchmark | Restricted to C/C++, only 4 large projects (extreme risk of repo memorization if split naively) |
| **Big-Vul / MSR 2020** *(Fan et al., 2020)* | C / C++ | Function-level & Diff | ~188,636 functions (10,900 vuln) | CVE-related git commits across 348 GitHub repositories | Open Research (MIT) | Real-world code, rich metadata (CWE IDs, CVE IDs, commit messages) | Significant label noise; Croft et al. showed up to ~30% inaccurate vulnerability boundaries; heavy class imbalance (~5.8% vuln) |
| **DiverseVul** *(Chen et al., 2023)* | C / C++ | Function-level | ~330,492 functions (18,945 vuln) | 7,514 vulnerability commits across 797 projects, 150 CWEs | Open / Permissive | Modern (covers up to 2023), systematically removes noise from Big-Vul, comprehensive CWE mappings | Limited to C/C++, requires aggressive near-deduplication |
| **Juliet Test Suite** *(NIST SAMATE)* | C / C++, Java | File & Function | ~64,000 synthetic test cases | NIST-constructed synthetic test suite covering 118 CWEs | Public Domain (US Govt) | Perfect ground truth, explicitly labeled safe and vulnerable variants, exact CWE assignment | **Synthetic code:** Lacks real-world programming nuances, variable naming, and complexity. Models trained solely on Juliet memorize synthetic templates and fail on production code |
| **CVEFixes** *(Bhandari et al., 2021)* | Multi-language (Python, C, C++, Java, PHP, Go, JS) | File, Function, Commit, Repo | ~5,495 CVEs, tens of thousands of functions across languages | NVD CVEs mapped directly to fixing commits across open-source repos | MIT License | **Multi-language support (includes high-quality Python subset)**, repository metadata, commit diffs, CWE mappings | Multi-language splits require language-specific normalization and tokenization |
| **D2A** *(IBM, 2021)* | C / C++ | Function-level | ~1.2M functions (auto-labeled) | Differential analysis run with static analyzers (Infer, etc.) on open-source projects | Apache-2.0 | Very large scale, paired positive/negative commits | Labels derived from static analyzer outputs, inheriting static analysis bias and false positives |

---

## 3. The Data Leakage Problem: Why Standard ML Benchmarks Lie

Recent software engineering research (*Chakraborty et al., "Deep Learning for Vulnerability Detection: Are We There Yet?", TSE 2021*) demonstrated that up to **80% of reported deep learning vulnerability detection accuracy is driven by data leakage and duplicate code memorization**.

### Leakage Mechanisms:
1. **Repository Overlap:**
   * If functions from the Linux kernel appear in both `train` and `test`, the model learns Linux kernel coding conventions, author idioms, and function naming rather than the underlying security vulnerability.
   * *Solution:* Implement **strict repository-level / project-level disjoint partitioning**. All code from Project $X$ must reside exclusively in one partition.
2. **Code Clones & Boilerplate:**
   * Identical or near-identical utility functions (e.g., hash functions, memory wrappers) are duplicated across hundreds of open-source repositories.
   * *Solution:* Execute **MinHash + Locality Sensitive Hashing (LSH)** with a Jaccard similarity threshold of $\theta \ge 0.80$ across the entire corpus before splitting.
3. **Temporal Leakage:**
   * Training on future vulnerabilities and testing on past ones can introduce anachronistic API assumptions.

---

## 4. VulnBERT Dataset Architecture & Pipeline

```mermaid
flowchart TD
    Raw[Raw Upstream Data: CVEFixes / DiverseVul / Juliet]
    --> Ingest[1. Ingestion & Schema Normalization]
    --> LangFilter[2. Language Filter & Syntax Validation]
    --> Deduplicate[3. Exact SHA-256 & MinHash Near-Deduplication]
    --> CWENorm[4. MITRE CWE Ontology Mapping]
    --> Split[5. Repository-Disjoint Partitioning]
    
    Split --> Train[data/train: 70% Disjoint Repos]
    Split --> Val[data/validation: 15% Disjoint Repos]
    Split --> Test[data/test: 15% Disjoint Repos]

    Test --> BaselineCheck[Baseline Evaluation]
    Train --> HFDataset[Hugging Face Dataset Artifact]
```

### Step 1: Ingestion & Normalization
* Store raw pristine files in `data/raw/` with verifiable checksums.
* Normalize heterogeneous fields into a unified schema:
  ```json
  {
    "sample_id": "uuid-v4",
    "project": "project_name_or_repo",
    "commit_hash": "commit_sha",
    "language": "python",
    "func_name": "process_user_data",
    "code": "def process_user_data(input): ...",
    "is_vulnerable": true,
    "cwe_id": "CWE-89",
    "vulnerability_type": "SQL_INJECTION",
    "source_dataset": "CVEFixes"
  }
  ```

### Step 2: Language Filtering & Syntax Validation
* For Python: Parse code using Python's native `ast.parse()`. Discard malformed snippets.
* For C/C++: Parse code using `tree-sitter-c` / `tree-sitter-cpp`.

### Step 3: Deduplication Protocol
* **Exact Deduplication:** Compute `hashlib.sha256(cleaned_code.encode())` to purge identical snippets.
* **Near-Duplicate Detection:** Tokenize code into 3-grams, compute MinHash signatures, and cluster with LSH ($Jaccard \ge 0.80$). Keep only one representative sample per cluster.

### Step 4: Repository-Disjoint Splitting
* Group all samples by `project`.
* Stratify project groups by class distribution (vulnerable vs. safe ratios).
* Allocate projects into:
  * **Train Set (70%)**
  * **Validation Set (15%)**
  * **Test Set (15%)**
* Formally verify that:
  $$\text{Projects}(\text{Train}) \cap \text{Projects}(\text{Validation}) \cap \text{Projects}(\text{Test}) = \emptyset$$

---

## 5. Recommended Strategic Dataset Approach for VulnBERT

To balance learning, research integrity, and immediate engineering viability, we recommend a **Dual-Track Phased Dataset Strategy**:

### Track A: Primary Track — Python Web & Systems Vulnerability Corpus (CVEFixes Python Subset + Curated Verification Pairs)
* **Why Python First?**
  * Highly relevant for modern web APIs, AI backends, and cloud microservices.
  * Rich ecosystem for AST parsing (`ast`, `astroid`) and static analysis (`bandit`, `semgrep`).
  * Direct alignment with our target CWEs (CWE-89 SQLi, CWE-78 Command Injection, CWE-22 Path Traversal, CWE-798 Hard-coded Credentials).
* **Data Sources:**
  1. **CVEFixes (Python subset):** Real-world vulnerability fixing commits from GitHub Python repositories.
  2. **SecurityEval / NIST synthetic verification pairs:** Paired safe and vulnerable examples providing clear, unequivocal ground truth for unit and regression testing.

### Track B: Secondary / Extension Track — C/C++ Corpus (DiverseVul / Big-Vul)
* **Why C/C++ Later?**
  * Classical memory safety and buffer vulnerabilities (CWE-119, CWE-416).
  * Ideal for comparing GraphCodeBERT and cross-language CodeBERT generalization in Phase 19.

---

## 6. Preprocessing & Reporting Deliverables (Phase 2)

During Phase 2 execution, the preprocessing pipeline will generate:
1. `data/processed/summary_statistics.json`:
   * Total functions processed
   * Duplicate functions pruned
   * Safe vs. Vulnerable counts
   * Distribution across CWEs
   * Distribution across projects/repositories
2. `data/processed/cwe_distribution.png`: Histogram visualization of class frequencies.
3. Partitioned datasets serialized in Apache Arrow / Parquet format for fast Hugging Face `datasets` loading.
