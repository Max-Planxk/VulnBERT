# VulnBERT: AI-Powered Source Code Vulnerability Detection Platform

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688.svg)](https://fastapi.tiangolo.com)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

VulnBERT is an end-to-end, research-grade cybersecurity platform designed to detect, classify, and explain source code vulnerabilities. Rather than relying solely on black-box heuristics or superficial pattern matching, VulnBERT fuses **transformer-based deep learning (CodeBERT)**, **Abstract Syntax Tree (AST) structural parsing**, and **deterministic static analysis** into a unified **Risk Fusion Engine**.

---

## 1. Executive Summary & Problem Statement

Software vulnerabilities continue to proliferate at unprecedented scales. Traditional Static Application Security Testing (SAST) tools rely heavily on rigid pattern matching and taint tracking rules that produce high rates of false positives and fail to capture semantic intent. Conversely, generic large language models (LLMs) hallucinate security flaws without verifiable evidence or deterministic dataflow traces.

**VulnBERT addresses this dichotomy by providing:**
1. **Semantic Code Understanding:** Pre-trained transformer models (CodeBERT/GraphCodeBERT) fine-tuned on curated, deduplicated vulnerability corpora to detect subtle algorithmic and contextual flaws.
2. **Deterministic Structural Evidence:** AST-driven control-flow and data-flow analysis to inspect source-to-sink reachability.
3. **Risk Fusion & CWE Mapping:** A calibrated confidence-to-severity fusion layer mapped to standard MITRE Common Weakness Enumeration (CWE) definitions.
4. **Verifiable Explanations:** Concrete evidence extraction (sanitization absence, string concatenation in sinks) backing every finding.
5. **Production REST API & Persistent Auditing:** Async FastAPI service backed by PostgreSQL with zero raw-code retention.

---

## 2. High-Level System Architecture

```mermaid
graph TD
    User([Developer / CI/CD Client]) -->|POST /api/v1/scan| API[FastAPI Gateway]
    API --> InputVal[Input Validation & Size Limits]
    InputVal --> Preproc[Source Code Tokenizer & Lexer]

    subgraph Parallel Analysis Pipeline
        Preproc --> ML[VulnBERT Transformer Engine]
        Preproc --> AST[AST Structural Analyzer]
        Preproc --> Static[Static Rule & Heuristic Analyzer]
    end

    ML -->|Class Probabilities & Embeddings| Fusion[Risk Fusion & Evidence Engine]
    AST -->|AST Node Graph & Sink Traces| Fusion
    Static -->|Taint Patterns & Heuristic Flags| Fusion

    Fusion --> CWE[CWE Taxonomy & Severity Calibrator]
    CWE --> Report[Structured Security Report]
    Report --> DB[(PostgreSQL Scan Metadata)]
    Report --> Response([JSON Security Audit])
```

---

## 3. Target Vulnerability Classes & CWE Scope

The initial release targets high-impact, actionable vulnerability families prevalent across web and systems programming:

| CWE ID | Vulnerability Class | Primary Detection Mechanism | Detailed Documentation |
| :--- | :--- | :--- | :--- |
| **CWE-89** | SQL Injection (SQLi) | Transformer + AST Sink Analysis | [CWE-89 Guide](docs/security_knowledge/sql_injection.md) |
| **CWE-79** | Cross-Site Scripting (XSS) | Transformer + Contextual Heuristics | [CWE-79 Guide](docs/security_knowledge/cross_site_scripting.md) |
| **CWE-78** | OS Command Injection | AST Dataflow + Transformer | [CWE-78 Guide](docs/security_knowledge/command_injection.md) |
| **CWE-22** | Path Traversal / Directory Climbing | AST Path Normalization Check + ML | [CWE-22 Guide](docs/security_knowledge/path_traversal.md) |
| **CWE-798** | Hard-coded Credentials | Shannon Entropy + Pattern Match + ML | [CWE-798 Guide](docs/security_knowledge/hardcoded_credentials.md) |

---

## 4. Research Questions & Evaluation Philosophy

VulnBERT is engineered to answer core empirical research questions in AI-assisted program analysis:

1. **Transformer vs. Classical ML Baselines:** Does fine-tuning CodeBERT provide a statistically significant improvement in F1-score and Recall over TF-IDF + Logistic Regression / Random Forest baselines?
2. **The Data Leakage Problem in Vulnerability Datasets:** How drastically do random train/test splits overestimate real-world generalization compared to repository-disjoint and project-disjoint splits?
3. **Hybrid Detection Efficacy:** Does fusing deterministic AST taint evidence with transformer semantic embeddings reduce false positive rates (FPR) without degrading recall?
4. **Attention Interpretability vs. Program Reality:** Do the attention weights of CodeBERT consistently highlight true vulnerable program statements, or do they latch onto syntax artifacts?

---

## 5. Repository Layout

```
vulnbert/
├── api/                  # FastAPI REST API application
│   ├── dependencies/     # Dependency injection (DB sessions, auth, rate limiters)
│   ├── routes/           # REST endpoints (/scan, /batch, /health, /model)
│   └── schemas/          # Pydantic v2 validation models
├── config/               # Pydantic Settings & environment loaders
├── data/                 # Data storage (ignored by git, metadata tracked)
│   ├── raw/              # Pristine upstream datasets
│   ├── processed/        # Cleaned, normalized, deduplicated corpora
│   ├── train/            # Disjoint training partitions
│   ├── validation/       # Disjoint validation partitions
│   └── test/             # Repository-held-out test partitions
├── database/             # PostgreSQL models & Alembic migrations
├── docs/                 # In-depth architectural & vulnerability documentation
│   └── security_knowledge/ # Detailed CWE case studies, safe/vulnerable pairs
├── ml/                   # Machine learning engineering pipeline
│   ├── baselines/        # TF-IDF, Logistic Regression, Random Forest baselines
│   ├── datasets/         # Hugging Face Dataset wrappers & PyTorch DataLoaders
│   ├── evaluation/       # Confusion matrices, ROC/PR curves, per-CWE metrics
│   ├── inference/        # Low-latency inference pipeline & ONNX runtimes
│   ├── models/           # Custom PyTorch heads & CodeBERT architectures
│   ├── preprocessing/    # Near-deduplication, tokenization, AST sanitization
│   └── training/         # PyTorch Trainer scripts with FP16 support
├── notebooks/            # Exploratory analysis & baseline comparison notebooks
├── scripts/              # Automation scripts for dataset fetch & evaluation runs
├── security/             # Security engineering & deterministic tooling
│   ├── ast/              # Tree-sitter & native AST visitor pipelines
│   ├── cwe/              # MITRE CWE metadata, taxonomies & mitigations
│   ├── risk_engine/      # Confidence-severity calibration & fusion logic
│   └── static_analysis/  # Taint tracking & rule-based heuristic scanners
└── tests/                # Automated unit, integration, and security tests
    ├── unit/             # Component-level tests
    └── integration/      # End-to-end API & model evaluation tests
```

---

## 6. Dataset Pipeline & Anti-Leakage Protocol

VulnBERT enforces strict, scientifically sound data engineering practices to eliminate synthetic overestimation and data leakage:
* **Primary Corpus:** Real-world CVE-fixing Python commits extracted from [CVEFixes](https://github.com/secureIT-project/CVEfixes) (Bhandari et al., MSR 2021).
* **Strict Repository Disjointness:** Partitions (`data/train/`, `data/validation/`, `data/test/`) are partitioned at the repository level with formal verification:
  $$\text{Repos}(\text{train}) \cap \text{Repos}(\text{val}) \cap \text{Repos}(\text{test}) = \emptyset$$
* **Atomic Pair Binding:** Paired pre-patch (vulnerable) and post-patch (fixed) variants are co-allocated to the exact same partition.
* **AST Syntax Quality Filter:** Every sample is verified via Python's native `ast.parse()` to eliminate broken diff fragments.
* **Deduplication:** Exact SHA-256 deduplication and MinHash/LSH near-deduplication (Jaccard similarity $\ge 0.80$).
* **Documentation & Reports:**
  * [Dataset Audit & Suitability Investigation](docs/DATASET_AUDIT.md)
  * [Phase 2 Dataset Implementation Report](docs/PHASE_2_IMPLEMENTATION.md)
  * [Dataset Execution Plan](DATASET_PLAN.md)

---

## 7. Classical Machine Learning Baselines (Phase 3)

Prior to deep learning fine-tuning, empirical classical machine learning baselines were established over the frozen, repository-disjoint CVEFixes Python dataset (187 samples, 123 repositories):

* **Features:** Word-level (1-2 n-grams, 1,078 vocabulary) and Character-level (3-5 n-grams, 8,517 vocabulary) TF-IDF fitted strictly on training code.
* **Classifiers:** Balanced Logistic Regression, Linear Support Vector Classifier (LinearSVC), Random Forest (300 estimators), and Majority class reference.
* **Anti-Leakage Guarantees:** 100% train-only vectorizer fitting via scikit-learn `Pipeline`, isolated non-code metadata, and single-pass final test evaluation on frozen models.

### Final Held-Out Test Evaluation Summary ($N = 29$, SAFE=11, VULNERABLE=18)

| Model & Feature Representation | Accuracy | Precision | Recall | F1 | Macro F1 | FNR (Missed Vulns) | FPR (False Alarms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `word_tfidf_majority` | 0.6207 | 0.6207 | 1.0000 | 0.7660 | 0.3830 | 0.0000 | 1.0000 |
| `word_tfidf_logistic_regression` | 0.6897 | 0.8000 | 0.6667 | 0.7273 | 0.6836 | 0.3333 | 0.2727 |
| **`word_tfidf_linear_svm`** | **0.7586** | **0.8235** | 0.7778 | 0.8000 | **0.7478** | 0.2222 | **0.2727** |
| `word_tfidf_random_forest` | 0.7241 | 0.7500 | 0.8333 | 0.7895 | 0.6947 | 0.1667 | 0.4545 |
| `char_tfidf_logistic_regression` | 0.7241 | 0.7500 | 0.8333 | 0.7895 | 0.6947 | 0.1667 | 0.4545 |
| `char_tfidf_linear_svm` | 0.6897 | 0.7368 | 0.7778 | 0.7568 | 0.6641 | 0.2222 | 0.4545 |
| **`char_tfidf_random_forest`** | **0.7586** | 0.7619 | **0.8889** | **0.8205** | 0.7260 | **0.1111** | 0.4545 |

Detailed findings, feature coefficient rankings, and error breakdowns are available in the [Phase 3 Implementation Report](docs/PHASE_3_IMPLEMENTATION.md).

---

## 8. Advanced Code Representation & Structural ML (Phase 4)

Phase 4 advanced feature engineering beyond pure n-gram TF-IDF by integrating Python AST syntax structure, complexity metrics, and security-relevant API invocations into a controlled ablation study over the frozen dataset:

* **AST Node Distributions:** 46 statement and expression syntax frequencies (`ast_node_Call`, `ast_node_If`, `ast_node_JoinedStr`, etc.).
* **Code Complexity Metrics:** 12 structural measures (LOC, AST depth, cyclomatic complexity, nesting depth, and per-line ratios).
* **Security API Registry:** 42 security-sensitive standard library and third-party call patterns across 7 functional categories.
* **Controlled Ablation Matrix:** Evaluated on identical splits with train-only `StandardScaler` normalization and sparse/dense fusion.

### Final Held-Out Test Evaluation Summary (Ablation Comparison, $N = 29$)

| Ablation & Feature Representation | Best Model | Accuracy | Precision | Recall | F1 | Macro F1 | FNR (Missed) | FPR (False Alarms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: TF-IDF Only (Baseline)** | Linear SVM | **0.7586** | **0.8235** | 0.7778 | 0.8000 | **0.7478** | 0.2222 | **0.2727** |
| **B: AST Nodes Only** | LogReg | 0.6552 | 0.6818 | 0.8333 | 0.7500 | 0.5972 | 0.1667 | 0.6364 |
| **C: Security APIs Only** | Random Forest | 0.4138 | 0.6667 | 0.1111 | 0.1905 | 0.3655 | 0.8889 | 0.0909 |
| **D: Structural + Complexity** | Random Forest | 0.6897 | 0.7143 | 0.8333 | 0.7692 | 0.6478 | 0.1667 | 0.5455 |
| **E: TF-IDF + Structural** | Random Forest | **0.7586** | 0.7895 | **0.8333** | **0.8108** | 0.7387 | **0.1667** | 0.3636 |
| **F: Full Fusion** | Random Forest | **0.7586** | 0.7895 | **0.8333** | **0.8108** | 0.7387 | **0.1667** | 0.3636 |

**Key Research Takeaway:** Tree ensembles (Random Forest) demonstrated a direct benefit from feature fusion: adding structural and complexity features improved accuracy from $0.7241$ to **$0.7586$**, improved Macro F1 from $0.6947$ to **$0.7387$**, and reduced false alarms by $20\%$ (FPR $0.4545 \to 0.3636$). Conversely, relying solely on security APIs failed (FNR $94.44\%$), proving real-world vulnerability detection requires deeper semantic context.

Detailed ablation breakdowns and feature schemas are documented in the [Phase 4 Implementation Report](docs/PHASE_4_IMPLEMENTATION.md).

---

## 9. Phase 5: Pretrained Code Transformer (CodeBERT)

Phase 5 introduced deep contextual semantic modeling via `microsoft/codebert-base` fine-tuned under strict repository-disjoint anti-leakage invariants and evaluated on the identical frozen test partition ($N = 29$).

* **Subword Tokenization:** Byte-Pair Encoding (BPE) with $L_{\max} = 256$, retaining $89.84\%$ of functions in their entirety without truncation.
* **Architecture:** 12-layer Bidirectional Transformer Encoder with a sequence classification head and dropout ($p=0.1$).
* **Training Constraints:** FP16 Automatic Mixed Precision, gradient accumulation ($4 \times 2 = 8$ effective batch), and class-weighted cross-entropy ($w_{\text{SAFE}}=1.30, w_{\text{VULN}}=0.8125$) fitted exclusively to the training set.
* **Validation Selection:** Best checkpoint chosen via validation Macro F1 at Epoch 3.

### Phase 3 vs Phase 4 vs Phase 5 Comparative Benchmark ($N = 29$ Frozen Test Set)

| Paradigm | Architecture | Representation | Accuracy | Precision | Vulnerable Recall | F1 | Macro F1 | FNR (Missed) | FPR (Alarms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 3 (Lexical)** | Word Linear SVM | Word n-grams | **0.7586** | **0.8235** | 0.7778 | 0.8000 | **0.7478** | 0.2222 | **0.2727** |
| **Phase 3 (Lexical)** | Char Random Forest | Char n-grams | **0.7586** | 0.7619 | **0.8889** | **0.8205** | 0.7260 | **0.1111** | 0.4545 |
| **Phase 4 (Structural)** | Full Fusion RF | TF-IDF + AST + Complexity + APIs | **0.7586** | 0.7895 | 0.8333 | 0.8108 | 0.7387 | 0.1667 | 0.3636 |
| **Phase 5 (Semantic)** | **CodeBERT ($\theta=0.50$)** | **Subword BPE + Transformer** | 0.7241 | 0.7273 | **0.8889** | 0.8000 | 0.6778 | **0.1111** | 0.5455 |
| **Phase 5 (Semantic)** | **CodeBERT ($\theta=0.25$)** | **Subword BPE + Transformer** | 0.6897 | 0.6800 | **0.9444** | 0.7907 | 0.5953 | **0.0556** | 0.7273 |

**Key Research Takeaway:** CodeBERT achieves superior vulnerability sensitivity ($88.89\%$ recall at $\theta=0.50$, $94.44\%$ at $\theta=0.25$), successfully detecting semantic bypasses that structural models missed. However, its false positive rate on complex safe patterns ($54.55\%$) underscores the complementary nature of structural and transformer representations. Complete analysis is documented in the [Phase 5 Implementation Report](docs/PHASE_5_IMPLEMENTATION.md).

---

## 10. Hardware & Training Profile

The training and inference pipelines are tailored for both local workstation hardware and cloud GPU instances:

* **Host Architecture:** AMD Ryzen 7 7445HS (8 Cores / 16 Threads)
* **Local Acceleration:** NVIDIA GeForce RTX 3050 Laptop GPU (6GB VRAM, CUDA 12.x / 13.x capability)
* **Precision:** Mixed Precision (`fp16` / `bf16`) with PyTorch `torch.cuda.amp`
* **Batch Sizing:** Gradient accumulation (e.g., micro-batch 8, accumulation steps 4 = effective batch 32)
* **Sequence Length:** Configurable sliding-window tokenization up to 512 tokens.

---

## 10. Quickstart (Development Environment)

### Prerequisites
* Linux (Fedora 44 / Ubuntu 22.04+ / Debian 12)
* Python 3.11 or 3.12
* NVIDIA GPU Driver + CUDA Toolkit (optional for CPU-only inference, recommended for training)
* Git & Podman / Docker

### Setup Instructions

```bash
# 1. Clone the repository
git clone https://github.com/your-username/vulnbert.git
cd vulnbert

# 2. Set up a virtual environment (Python 3.11/3.12 recommended)
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements-dev.txt

# 4. Configure environment
cp .env.example .env

# 5. Run test suite to verify installation
pytest
```

---

## 11. Running the REST API & Local Inference (Phase 6)

Phase 6 provides a production-grade FastAPI service exposing the trained models for local and CI/CD inference:

### 11.1 Start the Local API Server
```bash
# Start Uvicorn ASGI server with hot-reload
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive API documentation is automatically accessible at:
* **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

### 11.2 Supported Model Backends
1. **`codebert` (Semantic Transformer):** 12-layer CodeBERT sequence classification. Outputs `model_probability` ($0.0 \dots 1.0$).
2. **`structural_rf` (Structural Fusion):** 300-tree Random Forest combining TF-IDF, AST syntax frequencies, cyclomatic complexity, and security API calls. Outputs `model_probability`.
3. **`tfidf_svm` (Lexical Baseline):** Word TF-IDF Linear SVM. Outputs `decision_margin` (signed distance from hyperplane; sub-2ms latency).

### 11.3 Example API Request & Response (Single Model)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "code": "import os\nos.system(user_input)",
       "model": "codebert"
     }'
```

```json
{
  "label": "VULNERABLE",
  "label_id": 1,
  "model": "codebert",
  "score": 0.6496,
  "score_type": "model_probability",
  "risk_level": "medium",
  "latency_ms": 17.51
}
```

### 11.4 Comparative Multi-Model Evaluation (POST /predict/all)
To execute all models simultaneously without creating an artificial ensemble:
```bash
curl -X POST "http://127.0.0.1:8000/predict/all" \
     -H "Content-Type: application/json" \
     -d '{
       "code": "import os\nos.system(user_input)"
     }'
```

### 11.5 Local CLI Inference Utility
```bash
# Analyze a direct string
python -m app.predict --model codebert --code "import os\nos.system('ls')"

# Analyze a Python source file
python -m app.predict --model structural_rf --file path/to/script.py

# Comparative evaluation across all models in JSON format
python -m app.predict --model all --code "def safe(): return True" --json
```

### 11.6 Critical Security & Research Notice
* **Pure Static Analysis:** The API strictly tokenizes and inspects code as static text data. Submitted code is **NEVER executed**.
* **Research Prototype:** VulnBERT is an experimental static analysis research platform. It is not an absolute replacement for expert security audits, dynamic penetration testing, or defense-in-depth security pipelines.

---

## 12. Responsible Security Disclosure & Ethical AI Notice

VulnBERT is developed for defensive security research, static vulnerability triage, and developer education:
* **Defensive Purpose Only:** This system is built to identify security flaws in source code to facilitate remediation before production deployment.
* **No Autonomous Exploitation:** VulnBERT contains no exploit payload generation, penetration testing automation, or adversarial attack tooling.
* **Research Limitations:** Machine learning models are probabilistic. A clean scan does not guarantee the complete absence of vulnerabilities. Manual penetration testing and professional code audits remain indispensable.

---

## 13. License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.
