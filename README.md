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

| CWE ID | Vulnerability Class | Primary Detection Mechanism | Typical Security Risk |
| :--- | :--- | :--- | :--- |
| **CWE-89** | SQL Injection (SQLi) | Transformer + AST Sink Analysis | Unauthorized data exfiltration, database compromise |
| **CWE-79** | Cross-Site Scripting (XSS) | Transformer + Contextual Heuristics | Session hijacking, client-side script execution |
| **CWE-78** | OS Command Injection | AST Dataflow + Transformer | Arbitrary server-side remote code execution (RCE) |
| **CWE-22** | Path Traversal / Directory Climbing | AST Path Normalization Check + ML | Unauthorized filesystem reads / sensitive file access |
| **CWE-798** | Hard-coded Credentials | Shannon Entropy + Pattern Match + ML | Static key exposure, identity compromise |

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

## 6. Hardware & Training Profile

The training and inference pipelines are tailored for both local workstation hardware and cloud GPU instances:

* **Host Architecture:** AMD Ryzen 7 7445HS (8 Cores / 16 Threads)
* **Local Acceleration:** NVIDIA GeForce RTX 3050 Laptop GPU (6GB VRAM, CUDA 12.x / 13.x capability)
* **Precision:** Mixed Precision (`fp16` / `bf16`) with PyTorch `torch.cuda.amp`
* **Batch Sizing:** Gradient accumulation (e.g., micro-batch 8, accumulation steps 4 = effective batch 32)
* **Sequence Length:** Configurable sliding-window tokenization up to 512 tokens.

---

## 7. Quickstart (Development Environment)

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

## 8. Responsible Security Disclosure & Ethical AI Notice

VulnBERT is developed for defensive security research, static vulnerability triage, and developer education:
* **Defensive Purpose Only:** This system is built to identify security flaws in source code to facilitate remediation before production deployment.
* **No Autonomous Exploitation:** VulnBERT contains no exploit payload generation, penetration testing automation, or adversarial attack tooling.
* **Research Limitations:** Machine learning models are probabilistic. A clean scan does not guarantee the complete absence of vulnerabilities. Manual penetration testing and professional code audits remain indispensable.

---

## 9. License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.
