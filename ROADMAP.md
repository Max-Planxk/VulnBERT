# VulnBERT: Engineering Roadmap & Milestones

This document establishes the phased implementation roadmap for VulnBERT. Each milestone contains defined deliverables, technical dependencies, and concrete acceptance criteria.

---

## Milestone Overview

| Phase | Milestone Name | Focus Area | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Project Planning & Architecture | Architecture, Documentation, Project Scaffolding | **In Progress** |
| **Phase 1** | Cybersecurity Knowledge Base | Vulnerability Catalog, Attack Vectors, CWE Mapping | Planned |
| **Phase 2** | Dataset Engineering & Preprocessing | Ingestion, Deduplication, Anti-Leakage Splitting | Planned |
| **Phase 3** | Classical Machine Learning Baselines | TF-IDF, Logistic Regression, Random Forest | Planned |
| **Phase 4** | CodeBERT Binary Fine-Tuning | PyTorch, Hugging Face, Binary Classification | Planned |
| **Phase 5** | Multi-Class Vulnerability Detection | Multi-Class Classification across Target CWEs | Planned |
| **Phase 6** | AST Structural Analysis Engine | Tree-sitter / AST Visitor, Sink Identification | Planned |
| **Phase 7** | Static Analysis & Heuristic Engine | Taint Tracking, Regex/Entropy Scanners | Planned |
| **Phase 8** | Risk Fusion & Severity Engine | Evidence Aggregation, Confidence Calibration | Planned |
| **Phase 9** | Explainability & Evidence Extraction | Line-level attribution, Verifiable Evidence | Planned |
| **Phase 10** | Production FastAPI Service | Async REST API, Pydantic v2 Schemas, Sandboxing | Planned |
| **Phase 11** | PostgreSQL Data Layer | Async SQLAlchemy, Migrations, Scan Auditing | Planned |
| **Phase 12** | Containerization (Docker/Podman) | Multi-stage Dockerfile, Compose orchestration | Planned |
| **Phase 13** | Hugging Face Hub Publication | Model Card, Dataset Card, Open Weights | Planned |
| **Phase 14** | AWS Cloud Architecture | ECS/Fargate, RDS PostgreSQL, ECR, S3, CloudWatch | Planned |
| **Phase 15** | CI/CD Automation | GitHub Actions (Lint, Test, Security Scan) | Planned |
| **Phase 16** | Comprehensive Test Suite | Unit, Integration, Adversarial Security Tests | Planned |
| **Phase 17** | Interactive Frontend Dashboard | Web Dashboard for Interactive Triage & Scans | Planned |
| **Phase 18** | Optional LLM Explanation Layer | Context-Enriched Remediation Synthesis | Planned |
| **Phase 19** | Research & Ablation Study | Empirical Benchmarks, Academic Paper / Writeup | Planned |

---

## Detailed Phase Breakdown

### Phase 0 — Project Planning & Environment Scaffolding (Current)
* **Goal:** Establish a robust architectural foundation, repository skeleton, and development environment.
* **Deliverables:**
  * Workspace inspection and hardware capability analysis (NVIDIA RTX 3050 6GB VRAM, AMD Ryzen 7).
  * System architecture document (`ARCHITECTURE.md`).
  * Master roadmap (`ROADMAP.md`).
  * Comprehensive project guide (`README.md`).
  * Dataset strategy & comparative evaluation (`DATASET_PLAN.md`).
  * Package configuration (`requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `.env.example`).
* **Acceptance Criteria:**
  * Clean directory structure with tracked package initializers.
  * Explicit guidelines for anti-leakage dataset partitioning and model evaluation.

---

### Phase 1 — Cybersecurity Knowledge Base
* **Goal:** Create authoritative, practical documentation detailing target vulnerability families before engineering models.
* **Deliverables:**
  * `docs/security_knowledge/sql_injection.md`
  * `docs/security_knowledge/xss.md`
  * `docs/security_knowledge/command_injection.md`
  * `docs/security_knowledge/path_traversal.md`
  * `docs/security_knowledge/hardcoded_credentials.md`
  * Central CWE taxonomy registry (`security/cwe/registry.py`).
* **Acceptance Criteria:**
  * Each document includes: Definition, Mechanism, Vulnerable & Safe code pairs, MITRE CWE IDs, Static analysis challenges, and ML detection pitfalls.

---

### Phase 2 — Dataset Engineering & Anti-Leakage Pipeline
* **Goal:** Ingest, inspect, clean, deduplicate, and partition public vulnerability datasets without data leakage.
* **Deliverables:**
  * Ingestion scripts for vetted datasets (e.g., Big-Vul, DiverseVul, CVEFixes, Juliet).
  * Data normalization pipeline: Language filtering, label mapping, code whitespace cleanup.
  * Exact and near-duplicate detection via MinHash/Jaccard similarity.
  * Disjoint repository-level / project-level train/val/test splits.
  * Exploratory Data Analysis (EDA) report: Class distributions, sample counts, vocabulary stats.
* **Acceptance Criteria:**
  * Zero repository overlap between `data/train/` and `data/test/`.
  * Verified absence of duplicate functions.
  * Exported dataset artifacts ready for Hugging Face and PyTorch consumption.

---

### Phase 3 — Classical Machine Learning Baselines
* **Goal:** Establish empirical baseline models using traditional statistical ML.
* **Deliverables:**
  * Source code feature extractor: Subword/Token TF-IDF, N-gram vectorizer.
  * Binary classification baselines: Logistic Regression, Random Forest, Support Vector Machine (SVM).
  * Evaluation pipeline: Confusion matrix, Precision, Recall, F1, PR-AUC.
  * Serialized baseline models and benchmark comparison report (`ml/results/baseline_comparison.json`).
* **Acceptance Criteria:**
  * Documented baseline metrics serving as the benchmark that subsequent deep learning models must surpass.

---

### Phase 4 — CodeBERT Binary Fine-Tuning
* **Goal:** Fine-tune `microsoft/codebert-base` on the binary task (SAFE vs. VULNERABLE).
* **Deliverables:**
  * Hugging Face Dataset & PyTorch DataLoader integration.
  * PyTorch training loop with Automatic Mixed Precision (`fp16`) and gradient accumulation.
  * Custom classification head with dropout and layer normalization.
  * Evaluation checkpoints and test set validation.
* **Acceptance Criteria:**
  * CodeBERT demonstrates measurable improvement in Recall and F1 over classical baselines.
  * Out-of-memory (OOM) free execution on 6GB VRAM.

---

### Phase 5 — Multi-Class Vulnerability Detection
* **Goal:** Extend the transformer from binary classification to granular vulnerability type prediction.
* **Deliverables:**
  * Multi-class classification head predicting specific CWE classes (SQLi, Command Injection, Path Traversal, XSS, Safe).
  * Class-weighted loss functions to handle extreme class imbalances.
  * Per-class precision, recall, and confusion matrix visualizer.
* **Acceptance Criteria:**
  * Realistic multi-class predictions accompanied by calibrated softmax confidence scores.

---

### Phase 6 — AST Structural Analysis Engine
* **Goal:** Implement deterministic code parsing to inspect program structure and sensitive sinks.
* **Deliverables:**
  * Tree-sitter / Python AST visitor parsing functions into syntax trees.
  * Sensitive sink identifier for database calls, command execution, and file I/O.
  * Extraction of structural attributes (e.g., parameter usage, presence of string formatting).
* **Acceptance Criteria:**
  * Accurately flags dangerous sinks in synthetic and real-world code snippets without invoking ML.

---

### Phase 7 — Static Analysis & Heuristic Engine
* **Goal:** Implement complementary rule-based and entropy scanners.
* **Deliverables:**
  * Regex and pattern matchers for common vulnerability signatures.
  * Shannon entropy analyzer for high-entropy credential/token detection.
  * Sanitizer verification checks (e.g., verifying if sanitization calls wrap user input).
* **Acceptance Criteria:**
  * Accurately identifies known hard-coded keys and unsanitized parameters.

---

### Phase 8 — Risk Fusion & Severity Calibration
* **Goal:** Unify probabilistic ML predictions with deterministic AST/static evidence.
* **Deliverables:**
  * Conflict resolution matrix (reconciling ML confidence vs. static evidence).
  * Severity rating calculator (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
  * False-positive suppression heuristics.
* **Acceptance Criteria:**
  * Fused findings demonstrate lower false positive rates than ML alone and higher recall than static analysis alone.

---

### Phase 9 — Explainability & Evidence Generation
* **Goal:** Back every finding with concrete, human-verifiable evidence.
* **Deliverables:**
  * Line-number attribution mapping identified sinks and parameters back to source lines.
  * Attention map visualizer / integrated gradients for transformer token saliency.
  * Structured evidence array embedded in scan reports.
* **Acceptance Criteria:**
  * Every flagged vulnerability specifies exact lines and reasoning.

---

### Phase 10 — Production FastAPI Service
* **Goal:** Wrap the complete detection engine in a production-ready asynchronous REST API.
* **Deliverables:**
  * Routes: `/api/v1/scan`, `/api/v1/batch-scan`, `/api/v1/results/{id}`, `/api/v1/model`, `/api/v1/health`.
  * Pydantic v2 validation models.
  * Safety guards: Input payload size limits, request timeouts, rate limiting.
* **Acceptance Criteria:**
  * Sub-200ms latency for single-snippet scans on GPU; fully documented via Swagger / OpenAPI.

---

### Phase 11 — PostgreSQL Data Persistence
* **Goal:** Store scan history, findings, and metrics with privacy guarantees.
* **Deliverables:**
  * SQLAlchemy async ORM models for scans, findings, and CWE metadata.
  * Alembic database migration scripts.
  * SHA-256 code hashing (zero raw source code retention).
* **Acceptance Criteria:**
  * Full audit trail stored and queryable by scan ID.

---

### Phase 12 — Containerization (Docker / Podman)
* **Goal:** Provide one-command local reproducibility.
* **Deliverables:**
  * Multi-stage production `Dockerfile`.
  * `docker-compose.yml` orchestrating API and PostgreSQL services.
* **Acceptance Criteria:**
  * Application spins up cleanly via `docker compose up` / `podman compose up`.

---

### Phase 13 — Hugging Face Publication
* **Goal:** Release reproducible research artifacts to the open-source community.
* **Deliverables:**
  * Curated dataset uploaded to Hugging Face Datasets with comprehensive Dataset Card.
  * Model weights uploaded to Hugging Face Model Hub with detailed Model Card, licensing, and limitations.

---

### Phase 14 — AWS Cloud Deployment Architecture
* **Goal:** Prepare production-ready Infrastructure-as-Code and deployment configurations.
* **Deliverables:**
  * AWS ECS / Fargate task definitions.
  * ECR image build scripts.
  * RDS PostgreSQL configuration templates.
  * Secrets Manager & CloudWatch logging setup.

---

### Phase 15 — CI/CD Pipeline
* **Goal:** Automated testing, linting, and container builds on git push.
* **Deliverables:**
  * GitHub Actions workflows (`.github/workflows/ci.yml`).

---

### Phase 16 — Comprehensive Testing
* **Goal:** Unit, integration, and security regression testing.
* **Deliverables:**
  * Test suites covering all modules, including deliberate adversarial inputs (malformed syntax, huge files, injection strings).

---

### Phase 17 — Interactive Frontend Dashboard
* **Goal:** A clean web interface for interactive triage and security auditing.
* **Deliverables:**
  * Code submission editor, real-time vulnerability breakdown, CWE info, and history viewer.

---

### Phase 18 — Optional LLM Explanation Layer
* **Goal:** Generate natural-language developer remediation guidance for confirmed findings.
* **Deliverables:**
  * Grounded prompt templates synthesizing static evidence into step-by-step fix recommendations.

---

### Phase 19 — Advanced Research & Ablation Experiments
* **Goal:** Comprehensive academic and empirical evaluation.
* **Deliverables:**
  * Systematic ablation study comparing ML-only, Static-only, and Fused systems.
  * Final research paper / technical portfolio report.
