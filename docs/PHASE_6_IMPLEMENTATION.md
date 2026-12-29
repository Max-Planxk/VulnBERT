# VulnBERT Phase 6 — System Packaging & REST API Integration Report

**Document Status:** COMPLETE & VERIFIED  
**Phase:** 6 — System Packaging & REST API Integration  
**Framework:** FastAPI 0.141.1, Uvicorn 0.54.0, Pydantic v2 (2.13.5)  
**Execution Environment:** Linux x86_64, Python 3.11.16, PyTorch 2.14.0+cu130, scikit-learn 1.9.1, Transformers 5.17.0  
**Hardware Accelerator:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 13.0, Compute Capability 8.6) with automatic CPU fallback  

---

## 1. Executive Summary

Phase 6 transitions the VulnBERT project from isolated research experiments (Phases 3, 4, and 5) into an **asynchronous, production-ready inference service** with strict separation of concerns, enterprise security controls, and standardized API schemas.

### Primary Engineering Objectives Achieved:
1. **Unified Multi-Paradigm Inference Architecture:** Standardized REST endpoints serving Lexical (`tfidf_svm`), Structural Fusion (`structural_rf`), and Deep Semantic (`codebert`) models.
2. **Zero Code Execution Security Guarantee:** User-submitted source code is analyzed strictly as static text data via AST parsing and BPE tokenization. The API eliminates any dynamic evaluation (`eval`, `exec`, shell spawning).
3. **Scientific Score Honesty:** Clearly separates calibrated model probabilities ($0.0 \text{ to } 1.0$) from uncalibrated linear decision margins (signed Euclidean distances).
4. **Low-Latency Performance:** Sub-20ms warm inference for CodeBERT on CUDA, ~74ms for 300-tree Structural Random Forest, and sub-2ms for Linear SVM.
5. **Standalone CLI & REST API Interfaces:** Direct local CLI debugging (`python -m app.predict`) alongside standard OpenAPI-compliant endpoints (`GET /health`, `GET /models`, `POST /predict`, `POST /predict/all`).
6. **Container Packaging:** Production-ready `Dockerfile` and `.dockerignore` configured with unprivileged runtime security.

---

## 2. Inference Architecture & Layer Separation

The application architecture enforces strict decoupling between the HTTP transport layer, input validation, service orchestration, and model loading:

```text
                  HTTP Client / Developer / CI/CD Pipeline
                                    │
                                    ▼
                          FastAPI Gateway (app.main)
                      [Timing & UUID Request Middleware]
                                    │
                                    ▼
                         Pydantic Input Validation
                   [Size Guard: 64 KB, Non-Empty, Schema]
                                    │
                                    ▼
                            Route Handlers
                       [app.routes.predict / models]
                                    │
                                    ▼
                            InferenceService
                         [app.services.inference]
                                    │
                                    ▼
                             ModelRegistry
                       [app.services.model_loader]
           ┌────────────────────────┼────────────────────────┐
           ▼                        ▼                        ▼
      Phase 5: CodeBERT        Phase 4: Struct RF        Phase 3: TF-IDF SVM
   (Subword Tokenizer +     (AST + Complexity + APIs  (Word TF-IDF n-grams +
    Transformer Encoder)       + Random Forest)            Linear SVC)
           │                        │                        │
           └────────────────────────┼────────────────────────┘
                                    ▼
                         Score & Risk Normalizer
                      [Normalized Prediction Schema]
                                    │
                                    ▼
                         HTTP JSON Response (200)
```

### Directory Structure
```text
app/
├── __init__.py           # Package initializer
├── main.py               # FastAPI application entrypoint, lifespan, middleware
├── schemas.py            # Pydantic v2 request/response models & validation
├── dependencies.py       # Dependency injection providers
├── predict.py            # Local CLI debugging interface
├── core/
│   ├── __init__.py
│   └── config.py         # Pydantic BaseSettings & environment loader
├── routes/
│   ├── __init__.py       # Router registry
│   ├── health.py         # GET /health
│   ├── models.py         # GET /models
│   └── predict.py        # POST /predict, POST /predict/all
└── services/
    ├── __init__.py
    ├── model_loader.py   # ModelRegistry singleton & artifact cache
    └── inference.py      # InferenceService orchestration & score calibration
```

---

## 3. Supported Model Backends & Artifact Loading

All models use the **exact fitted artifacts** produced during earlier research phases without retraining or refitting:

| Identifier | Paradigm | Source Artifact Path | Preprocessing Pipeline | Output Score Type |
| :--- | :--- | :--- | :--- | :--- |
| **`codebert`** | Semantic Transformer | `experiments/phase5/models/codebert_seed42_best/` | CodeBERT BPE Subword Tokenizer ($L_{\max}=256$) | `model_probability` ($0.0 \dots 1.0$) |
| **`structural_rf`** | Structural Fusion | `experiments/phase4/models/exp_f_full_fusion_word_random_forest.joblib` | Fitted `StructuralFeatureFusion` (TF-IDF + AST + Complexity + APIs) | `model_probability` ($0.0 \dots 1.0$) |
| **`tfidf_svm`** | Lexical Baseline | `experiments/phase3/models/word_tfidf_linear_svm.joblib` | Fitted Word `TfidfVectorizer` ($n=1..2$, 5000 max features) | `decision_margin` (signed float) |

### Memory Management & Device Placement
- **Startup Caching:** Models are loaded into memory once during application startup in the `lifespan` handler.
- **Hardware Optimization:** When CUDA is available, CodeBERT weights are placed on the GPU and executed using `torch.no_grad()`. Peak allocated GPU VRAM is **$\approx 484.86 \text{ MB}$**, leaving ample memory on the 6 GB RTX 3050 Laptop GPU.
- **CPU Fallback:** When CUDA is disabled or unavailable, `ModelRegistry` falls back to CPU execution without configuration changes.

---

## 4. API Endpoints Specification

### 4.1 GET /health
Checks service operational health, active execution device, and loaded backends.

**Response (200 OK):**
```json
{
  "status": "healthy",
  "service": "VulnBERT Vulnerability Detection Service",
  "version": "0.6.0",
  "device": "cuda",
  "models_loaded": ["codebert", "structural_rf", "tfidf_svm"],
  "uptime_seconds": 124.52
}
```

### 4.2 GET /models
Enumerates supported model identifiers, paradigms, and runtime loading status.

**Response (200 OK):**
```json
{
  "models": ["codebert", "structural_rf", "tfidf_svm"],
  "details": {
    "codebert": {
      "identifier": "codebert",
      "name": "CodeBERT Bidirectional Transformer",
      "paradigm": "semantic_transformer",
      "score_type": "model_probability",
      "loaded": true,
      "description": "12-layer pretrained CodeBERT encoder fine-tuned for semantic vulnerability detection."
    },
    "structural_rf": {
      "identifier": "structural_rf",
      "name": "Structural Full Fusion Random Forest",
      "paradigm": "structural_fusion",
      "score_type": "model_probability",
      "loaded": true,
      "description": "300-tree Random Forest fitted on TF-IDF + AST syntax nodes + complexity + security API features."
    },
    "tfidf_svm": {
      "identifier": "tfidf_svm",
      "name": "TF-IDF Word Linear SVM",
      "paradigm": "lexical_tfidf",
      "score_type": "decision_margin",
      "loaded": true,
      "description": "Linear Support Vector Machine fitted on word-level TF-IDF n-grams (n=1..2)."
    }
  }
}
```

### 4.3 POST /predict
Analyzes submitted Python source code using a single chosen backend.

**Request:**
```json
{
  "code": "import os\nos.system(user_input)",
  "model": "codebert"
}
```

**Response (200 OK):**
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

### 4.4 POST /predict/all
Executes all loaded model backends independently on the same code snippet, enabling cross-paradigm comparison without inventing an artificial ensemble.

**Request:**
```json
{
  "code": "import os\nos.system(user_input)"
}
```

**Response (200 OK):**
```json
{
  "predictions": {
    "codebert": {
      "label": "VULNERABLE",
      "label_id": 1,
      "model": "codebert",
      "score": 0.6496,
      "score_type": "model_probability",
      "risk_level": "medium",
      "latency_ms": 17.51
    },
    "structural_rf": {
      "label": "VULNERABLE",
      "label_id": 1,
      "model": "structural_rf",
      "score": 0.8933,
      "score_type": "model_probability",
      "risk_level": "critical",
      "latency_ms": 74.45
    },
    "tfidf_svm": {
      "label": "VULNERABLE",
      "label_id": 1,
      "model": "tfidf_svm",
      "score": 0.3369,
      "score_type": "decision_margin",
      "risk_level": "medium",
      "latency_ms": 1.71
    }
  },
  "total_latency_ms": 93.67
}
```

---

## 5. Security & Input Sanitization Controls

1. **Strictly Passive Code Analysis:**  
   Code submitted to `/predict` or `/predict/all` is tokenized by CodeBERT or parsed into an Abstract Syntax Tree via Python's `ast.parse()`. Neither `eval()`, `exec()`, `importlib`, nor `subprocess` is ever invoked on user input.
2. **Payload Size Guard:**  
   Input payloads exceeding `MAX_REQUEST_SIZE_BYTES` ($65,536 \text{ bytes} = 64 \text{ KB}$) are rejected immediately at the Pydantic validation stage with HTTP 400 Bad Request, preventing memory-exhaustion Denial-of-Service (DoS) attacks.
3. **Empty Input Guard:**  
   Empty or whitespace-only code strings are rejected with descriptive validation feedback.
4. **Information Leakage Prevention:**  
   - Internal Python tracebacks are suppressed in HTTP 500 handlers.
   - Structured logging captures request IDs, endpoints, latency, and status codes; raw source code and confidential tokens are never written to server logs.
   - Unprivileged container execution (`USER vulnbert`).

---

## 6. Inference Latency & Resource Benchmark

Benchmark Report: [`experiments/phase6/benchmarks/latency_benchmark.json`](file:///home/manas/Projects/vulnbert/experiments/phase6/benchmarks/latency_benchmark.json)  
Summary Report: [`experiments/phase6/reports/phase6_summary.json`](file:///home/manas/Projects/vulnbert/experiments/phase6/reports/phase6_summary.json)  
Hardware: NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA 13.0), AMD Ryzen 7 7445HS.

### Measured Latency Statistics (20 iterations per benchmark)

| Model Backend | Snippet Scale | Cold Latency (First Call) | Warm Mean Latency | Warm Median Latency | P95 Latency | P99 Latency | GPU Memory Allocated |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`codebert`** | Short (5 LOC, 20 tokens) | $24.71 \text{ ms}$ | **$17.51 \text{ ms}$** | $17.39 \text{ ms}$ | $18.42 \text{ ms}$ | $20.10 \text{ ms}$ | $484.86 \text{ MB}$ |
| **`codebert`** | Medium (25 LOC, 120 tokens) | $17.65 \text{ ms}$ | **$17.39 \text{ ms}$** | $17.30 \text{ ms}$ | $18.25 \text{ ms}$ | $19.45 \text{ ms}$ | $484.86 \text{ MB}$ |
| **`structural_rf`**| Short (5 LOC, 20 tokens) | $84.20 \text{ ms}$ | **$74.45 \text{ ms}$** | $74.20 \text{ ms}$ | $81.50 \text{ ms}$ | $83.60 \text{ ms}$ | $484.86 \text{ MB}$ |
| **`structural_rf`**| Medium (25 LOC, 120 tokens) | $76.85 \text{ ms}$ | **$74.40 \text{ ms}$** | $74.00 \text{ ms}$ | $78.20 \text{ ms}$ | $79.37 \text{ ms}$ | $484.86 \text{ MB}$ |
| **`tfidf_svm`** | Short (5 LOC, 20 tokens) | $2.09 \text{ ms}$ | **$1.71 \text{ ms}$** | $1.68 \text{ ms}$ | $2.38 \text{ ms}$ | $2.45 \text{ ms}$ | $484.86 \text{ MB}$ |
| **`tfidf_svm`** | Medium (25 LOC, 120 tokens) | $1.32 \text{ ms}$ | **$1.41 \text{ ms}$** | $1.31 \text{ ms}$ | $1.87 \text{ ms}$ | $2.03 \text{ ms}$ | $484.86 \text{ MB}$ |

### Engineering Latency Insights:
1. **Linear SVM (`tfidf_svm`):** Fastest backend with sub-2ms latency ($1.41 - 1.71 \text{ ms}$), ideal for pre-commit git hooks and real-time IDE linting.
2. **Deep Semantic Transformer (`codebert`):** Highly optimized at $\approx 17.5 \text{ ms}$ on GPU via PyTorch FP16 execution, making it viable for interactive PR scanning.
3. **Structural Fusion (`structural_rf`):** $\approx 74.4 \text{ ms}$ latency driven by comprehensive AST node traversal, cyclomatic complexity calculations, and evaluation across 300 random forest trees.

---

## 7. Containerization & Deployment Preparation

A production `Dockerfile` and `.dockerignore` were developed for containerized environments:
- **Base Image:** `python:3.11-slim`
- **Security:** Non-root user `vulnbert` (UID 1000)
- **Image Size Minimization:** Dataset partitions (`data/`), unit tests, git metadata, and training caches are strictly excluded via `.dockerignore`.
- **Artifact Inclusion:** Only the 3 serialized model files required for inference are copied into the container image:
  - `experiments/phase3/models/word_tfidf_linear_svm.joblib`
  - `experiments/phase4/models/exp_f_full_fusion_word_random_forest.joblib`
  - `experiments/phase5/models/codebert_seed42_best/`
- **Healthcheck:** Configured with `curl -f http://localhost:8000/health`.

---

## 8. Testing & Quality Assurance

### 8.1 Test Breakdown

| Test Suite | File Path | Tests Run | Pass Rate | Focus |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 6 API Unit Tests** | [`tests/unit/test_phase6_api.py`](file:///home/manas/Projects/vulnbert/tests/unit/test_phase6_api.py) | **14** | **100%** | Mocked offline tests covering routes, error codes, Pydantic guards, and security constraints |
| **Phase 6 Integration Tests** | [`tests/integration/test_phase6_inference.py`](file:///home/manas/Projects/vulnbert/tests/integration/test_phase6_inference.py) | **4** | **100%** | Live end-to-end execution against real Phase 3, 4, 5 model artifacts |
| **Full Regression Suite** | `tests/unit/` (Phases 1–6) | **68** | **100%** | Zero regressions across CWE registry, dataset pipeline, ML baselines, structural features, and transformer |

```bash
# Execute unit tests
.venv/bin/python -m unittest tests/unit/test_phase6_api.py

# Execute full regression test suite
.venv/bin/python -m unittest discover -s tests/unit
```

---

## 9. Known Limitations

1. **Single-File Function Scope:** The current inference engine operates on single Python functions or snippets up to 256 tokens. Inter-file call graphs and multi-module taint tracking are not yet supported.
2. **Dynamic Language Challenges:** Complex metaclasses, `getattr` reflection, and dynamic code generation are opaque to AST-level pattern extractors.
3. **No Dynamic Taint Analysis:** AST and CodeBERT rely on syntactic and semantic patterns; they do not perform runtime taint propagation.

---

## 10. Conclusion & Next Recommended Phase

Phase 6 successfully packages the VulnBERT multi-paradigm research pipeline into a hardened, high-throughput REST API service and CLI utility. With local inference, validation, and container preparation complete, the project is architecturally ready for:

* **Phase 7 — Static Analysis & Heuristic Engine:** Implementing explicit source-to-sink taint tracking and security rule matching to provide deterministic evidence supporting ML predictions.
* **Phase 8 — Risk Fusion Engine:** Calibrating and combining lexical, structural, and semantic confidence scores into an aggregated composite risk score.
