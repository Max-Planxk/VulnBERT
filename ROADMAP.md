# VulnBERT: Engineering Roadmap & Milestones

This document establishes the phased implementation roadmap for VulnBERT. Each milestone contains defined deliverables, technical dependencies, and concrete acceptance criteria.

---

## Milestone Overview

| Phase | Milestone Name | Focus Area | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Project Planning & Architecture | Architecture, Documentation, Project Scaffolding | **Completed** |
| **Phase 1** | Cybersecurity Knowledge Base | Vulnerability Catalog, Attack Vectors, CWE Mapping | **Completed** |
| **Phase 2** | Dataset Engineering & Preprocessing | Ingestion, Deduplication, Anti-Leakage Splitting | **Completed** |
| **Phase 3** | Classical Machine Learning Baselines | TF-IDF, Logistic Regression, Linear SVM, Random Forest | **Completed** |
| **Phase 4** | Advanced Code Representation & Structural ML | AST Parsing, Complexity, Security APIs, Feature Fusion | **Completed** |
| **Phase 5** | Transformer-Based Semantic Vulnerability Detection | Pretrained CodeBERT, Subword BPE, Binary Classification | **Completed** |
| **Phase 6** | System Packaging & REST API Integration | FastAPI Service, Multi-Model Inference Engine, Containerization | **Completed** |
| **Phase 7** | Static Analysis & Heuristic Engine | Taint Tracking, Regex/Entropy Scanners | **Completed** |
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

### Phase 0 — Project Planning & Environment Scaffolding (Completed)
* **Goal:** Establish a robust architectural foundation, repository skeleton, and development environment.
* **Deliverables:**
  * [x] Workspace inspection and hardware capability analysis (NVIDIA RTX 3050 6GB VRAM, AMD Ryzen 7).
  * [x] System architecture document (`ARCHITECTURE.md`).
  * [x] Master roadmap (`ROADMAP.md`).
  * [x] Comprehensive project guide (`README.md`).
  * [x] Dataset strategy & comparative evaluation (`DATASET_PLAN.md`).
  * [x] Package configuration (`requirements.txt`, `requirements-dev.txt`, `pyproject.toml`, `.env.example`).
* **Acceptance Criteria:**
  * [x] Clean directory structure with tracked package initializers.
  * [x] Explicit guidelines for anti-leakage dataset partitioning and model evaluation.

---

### Phase 1 — Cybersecurity Knowledge Base (Completed)
* **Goal:** Create authoritative, practical documentation detailing target vulnerability families before engineering models.
* **Deliverables:**
  * [x] `docs/security_knowledge/sql_injection.md` (CWE-89)
  * [x] `docs/security_knowledge/cross_site_scripting.md` (CWE-79)
  * [x] `docs/security_knowledge/command_injection.md` (CWE-78)
  * [x] `docs/security_knowledge/path_traversal.md` (CWE-22)
  * [x] `docs/security_knowledge/hardcoded_credentials.md` (CWE-798)
  * [x] Central CWE taxonomy registry (`security/cwe/models.py`, `security/cwe/registry.py`).
  * [x] Unit test suite (`tests/unit/test_cwe_registry.py`).
* **Acceptance Criteria:**
  * [x] Each document covers all 17 required sections (Definitions, Impact, Mechanisms, Safe/Vulnerable pairs, Sources, Sinks, ML/AST/Static challenges, Dataset considerations, Remediation, References).
  * [x] Centralized, immutable CWE registry with unique normalized IDs, category mapping, baseline severities, and lookup failure handling.
  * [x] 100% passing unit tests for CWE registry.

---

### Phase 2 — Dataset Engineering & Anti-Leakage Pipeline (Completed)
* **Goal:** Ingest, inspect, clean, deduplicate, and partition public vulnerability datasets without data leakage.
* **Deliverables:**
  * [x] Authoritative dataset audit & candidate investigation (`docs/DATASET_AUDIT.md`).
  * [x] Normalized internal schema and reproducibility manifest design (`ml/datasets/schema.py`).
  * [x] Anti-leakage protocol & atomic pair isolation design (`ml/preprocessing/splitter.py`).
  * [x] Ingestion & pristine preservation of raw datasets in `data/raw/` with verified checksums.
  * [x] AST syntax validator & code cleaner (`ml/preprocessing/cleaner.py`, `ast.parse()`).
  * [x] Exact SHA-256 and MinHash/LSH near-deduplication pipeline (`ml/preprocessing/deduplication.py`).
  * [x] Stratified repository-disjoint partition generation (`data/train/`, `data/validation/`, `data/test/`).
  * [x] Exploratory Data Analysis (EDA) summary statistics report (`data/processed/summary_statistics.json`).
  * [x] Comprehensive test suite (`tests/unit/test_dataset_pipeline.py`).
  * [x] Phase 2 technical implementation report (`docs/PHASE_2_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] Zero repository overlap between `data/train/`, `data/validation/`, and `data/test/`.
  * [x] Verified absence of duplicate functions (13 exact duplicates pruned).
  * [x] 100% of processed samples pass AST syntax validation without errors.
  * [x] Exported dataset artifacts ready for Hugging Face and PyTorch consumption.

---

### Phase 3 — Classical Machine Learning Baselines (Completed)
* **Goal:** Establish empirical baseline models using traditional statistical ML.
* **Deliverables:**
  * [x] Source code feature extractors: Word-level (1-2 n-grams) & Character-level (3-5 n-grams) TF-IDF vectorizers (`ml/features/tfidf.py`).
  * [x] Baseline classifiers: Balanced Logistic Regression, Linear SVM, Random Forest, and Majority baseline (`ml/models/baseline_classifiers.py`).
  * [x] Cybersecurity evaluation metrics module (`ml/evaluation/metrics.py`): Accuracy, Precision, Recall, F1, Macro F1, Weighted F1, Vulnerability Recall, FNR, FPR, and 2x2 Confusion Matrices.
  * [x] Master reproducible experiment runner (`ml/experiments/run_baselines.py`): Zero-leakage verification, train-only pipeline fitting, validation selection, single-pass test evaluation, and synthetic control sanity check.
  * [x] Artifact generation: Confusion matrix plots, linear feature importance, detailed test error analysis, and Phase 3 manifest (`experiments/phase3/`).
  * [x] Comprehensive test suite (`tests/unit/test_baseline_ml.py`) with 15 passing tests.
  * [x] Technical implementation report (`docs/PHASE_3_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] Rigorous anti-leakage verified (zero repository overlap, train-only TF-IDF fitting, metadata isolation).
  * [x] Complete benchmark results table established (Linear SVM achieved test Macro F1 of 0.7478; Random Forest achieved Vulnerability Recall of 0.8889).
  * [x] Documented baseline metrics serving as the benchmark that subsequent deep learning models must surpass.

---

### Phase 4 — Advanced Code Representation & Structural ML (Completed)
* **Goal:** Investigate whether structural information in Python ASTs, complexity metrics, and security API calls provides predictive signal beyond lexical TF-IDF.
* **Deliverables:**
  * [x] Python AST Feature Extractor (`ml/features/ast_features.py`): Frequency distribution over 46 AST syntax node types.
  * [x] Code complexity metrics module: LOC, AST tree depth, cyclomatic-like branch counts, nesting depth, and per-line normalization ratios.
  * [x] Security-relevant API catalog (`security/apis/registry.py`): Controlled registry of 42 security-sensitive API calls across 7 categories.
  * [x] Feature scaling and fusion transformer (`ml/features/fusion.py`): `StructuralFeatureFusion` with leakage-safe train-only `StandardScaler` and sparse/dense concatenation.
  * [x] Systematic 6-stage ablation experiment suite (`configs/phase4_structural.yaml`, `ml/experiments/run_phase4_structural.py`).
  * [x] Full artifact suite: Machine-readable results, feature schema (`experiments/phase4/features/feature_schema.json`), confusion matrices, ablation summaries, and manifest.
  * [x] Comprehensive test suite (`tests/unit/test_phase4_features.py`) with 11 passing tests.
  * [x] Technical implementation report (`docs/PHASE_4_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] Rigorous anti-leakage verified (zero repository overlap, train-only scaling and vectorization).
  * [x] Controlled ablation matrix completed across all three classical models (Linear SVM, Logistic Regression, Random Forest).
  * [x] Documented empirical trade-offs: Random Forest with Full Fusion improved accuracy to 0.7586, Macro F1 to 0.7387, and reduced False Positive Rate by 20% (0.4545 -> 0.3636).

---

### Phase 5 — Transformer-Based Semantic Vulnerability Detection (Completed)
* **Goal:** Fine-tune `microsoft/codebert-base` on the binary vulnerability detection task (SAFE vs. VULNERABLE) under strict anti-leakage invariants.
* **Deliverables:**
  * [x] Hugging Face Tokenizer abstraction & token length distribution audit across splits (`ml/transformers/tokenizer.py`).
  * [x] PyTorch `Dataset` & `DataLoader` integration with strict metadata isolation (`ml/transformers/dataset.py`).
  * [x] Binary Sequence Classifier head with class-weighted cross-entropy loss computed strictly from training labels (`ml/models/transformer_classifier.py`).
  * [x] PyTorch training loop with Automatic Mixed Precision (`fp16` on CUDA), gradient accumulation, and validation-driven early stopping (`ml/transformers/training.py`).
  * [x] Evaluation engine with validation threshold tuning, synthetic control evaluation, and cross-phase error analysis (`ml/transformers/evaluation.py`).
  * [x] Single-command reproducible experiment runner (`ml/experiments/run_phase5_transformer.py`).
  * [x] Unit test suite (`tests/unit/test_phase5_transformer.py`) covering all 12 acceptance requirements with fast mock fixtures.
  * [x] Technical implementation report (`docs/PHASE_5_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] CodeBERT demonstrates high sensitivity (Vulnerable Recall $88.89\%$, FNR $11.11\%$, detecting 16 of 18 test vulnerabilities).
  * [x] Out-of-memory (OOM) free execution on 6GB VRAM (peak memory maintained under 3.2 GB on RTX 3050 Laptop GPU).
  * [x] Zero data leakage: repository-disjointness verified, train-only class weighting, single-pass test evaluation.
  * [x] Cross-phase comparative benchmark established against Phase 3 (Lexical) and Phase 4 (Structural Fusion).

---

### Phase 6 — System Packaging & REST API Integration (Completed)
* **Goal:** Convert validated research pipelines (Phase 3 Lexical SVM, Phase 4 Structural RF, Phase 5 CodeBERT) into a robust, passive, multi-model production inference API and CLI.
* **Deliverables:**
  * [x] FastAPI production inference service (`app/main.py`) with lifespan model loading and request logging middleware.
  * [x] Pydantic v2 schemas (`app/schemas.py`) for single-model and comparative multi-model requests/responses.
  * [x] Model registry and inference engine (`app/services/`) supporting CodeBERT, Structural Fusion RF, and Lexical TF-IDF SVM with device awareness (CUDA/CPU) and score honesty.
  * [x] REST endpoints: `GET /health`, `GET /models`, `POST /predict`, `POST /predict/all`.
  * [x] Standalone CLI interface (`app/predict.py`) supporting string, file, and JSON output modes.
  * [x] Latency and resource benchmark suite (`experiments/phase6/benchmarks/benchmark_latency.py`).
  * [x] Container packaging with multi-stage non-root `Dockerfile` and `.dockerignore`.
  * [x] Unit test suite (`tests/unit/test_phase6_api.py`) and live artifact integration test suite (`tests/integration/test_phase6_inference.py`).
  * [x] Technical implementation report (`docs/PHASE_6_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] High-throughput inference verified on RTX 3050 Laptop GPU (CodeBERT ~17.4ms, SVM ~1.4ms).
  * [x] Absolute code non-execution guarantee (passive AST/token analysis only, zero `eval`/`exec`/subprocesses).
  * [x] Scientific score honesty: clear separation between calibrated probability ($0.0 \dots 1.0$) and signed decision margin.
  * [x] 64 KB payload size limits enforced with HTTP 413, empty/whitespace inputs rejected with HTTP 422.
  * [x] 100% test pass rate across unit and integration suites with zero regressions.

---

### Phase 7 — Static Analysis & Heuristic Engine (Completed)
* **Goal:** Implement complementary rule-based and entropy scanners.
* **Deliverables:**
  * [x] Regex and pattern matchers for common vulnerability signatures across 12 rules (`security/static_analysis/rules.py`).
  * [x] Shannon entropy analyzer with character-set classification and false-positive suppression for high-entropy credential/token detection (`security/static_analysis/entropy.py`).
  * [x] Sanitizer verification checks verifying if defensive functions wrap user input (`security/static_analysis/sanitizers.py`).
  * [x] Intra-procedural AST taint tracker tracking parameter and request flows to sensitive sinks (`security/ast/taint.py`).
  * [x] Master static coordinator engine with multi-engine correlation and deduplication (`security/static_analysis/engine.py`).
  * [x] REST API integration (`POST /scan/static`) and CLI static scan support (`python -m app.predict --static`).
  * [x] Comprehensive test suite (`tests/unit/test_phase7_static_analysis.py`) with 30 passing tests (102 tests passing across repository).
  * [x] Technical implementation report (`docs/PHASE_7_IMPLEMENTATION.md`).
* **Acceptance Criteria:**
  * [x] Accurately identifies known hard-coded keys and unsanitized parameters.
  * [x] Verified suppression of false positives when sanitizers (shlex.quote, parameterized DB calls, secure_filename, html.escape) are applied.
  * [x] Sub-millisecond scan execution speed (~0.3ms per snippet) with pure static non-execution guarantees.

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
