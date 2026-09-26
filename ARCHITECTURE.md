# VulnBERT: System Architecture & Technical Specification

## 1. System Vision & Problem Statement

Modern software security relies heavily on two divergent paradigms:
1. **Deterministic Static Application Security Testing (SAST):** Rule-based tools (e.g., Semgrep, Bandit, Flawfinder) match syntactic patterns and basic taint flows. While explainable, they struggle with semantic variance, generating excessive false positives and missing novel vulnerability variants.
2. **Generative Large Language Models (LLMs):** While expressive, LLMs frequently hallucinate vulnerabilities, lack reproducible confidence scores, are computationally prohibitive for high-throughput CI/CD scans, and often leak proprietary source code to third-party endpoints.

**VulnBERT** bridges this divide by deploying a **Hybrid Tri-Engine Architecture**:
* **Semantic Engine:** A specialized, locally fine-tuned code transformer (CodeBERT) capturing deep structural and syntactic context.
* **Structural Engine:** Tree-sitter / native Abstract Syntax Tree (AST) analysis that constructs node graphs and checks parameter flows.
* **Deterministic Engine:** Pattern-based and heuristic static checks targeted at known dangerous sinks.
* **Risk Fusion Engine:** A Bayesian-inspired or calibrated heuristic layer that aggregates signals from all three engines, cross-references CWE taxonomy, assigns confidence, and produces human-verifiable evidence.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    subgraph ClientLayer [Client & Integration Layer]
        CLI[Developer CLI]
        IDE[IDE Extension]
        CI[CI/CD Pipeline]
    end

    subgraph APILayer [API Gateway & Ingestion - FastAPI]
        Gateway[REST Gateway /api/v1]
        RateLimit[Token-Bucket Rate Limiter]
        Validator[Pydantic v2 Schema & Payload Inspector]
        SizeGuard[Memory & Token Size Guard (<1MB, <10k lines)]
    end

    subgraph PreprocessingLayer [Code Ingestion & Lexing]
        Normalizer[Language Detector & Code Normalizer]
        Hasher[SHA-256 Code Fingerprinter]
        ASTLexer[Lexer & Tree-sitter Parser]
    end

    subgraph ParallelEngine [Parallel Tri-Engine Analysis]
        direction TB
        subgraph SemanticBranch [1. Deep Learning / Semantic]
            Tokenizer[BPE Code Tokenizer]
            Transformer[CodeBERT Transformer Encoder]
            Head[Classification Head + Softmax]
        end

        subgraph ASTBranch [2. AST Structural Analysis]
            ASTParser[AST Node Hierarchy]
            SinkFinder[Sensitive Sink Identification]
            TaintTracer[Source-to-Sink Taint Tracer]
        end

        subgraph StaticBranch [3. Static Heuristics]
            RuleMatcher[Regex & Entropy Patterns]
            SanitizerCheck[Sanitization Pattern Scanner]
        end
    end

    subgraph FusionLayer [Risk Fusion & Classification Engine]
        EvidenceAgg[Evidence Aggregator & Conflict Resolver]
        ConfidenceCalib[Confidence Calibrator]
        CWEMapper[MITRE CWE Ontology Mapper]
        SeverityEngine[Severity & Impact Evaluator]
    end

    subgraph PersistenceLayer [Storage & Audit]
        AuditLog[(PostgreSQL Database)]
        ModelStore[(Local / S3 Checkpoint Registry)]
    end

    subgraph OutputLayer [Result Presentation]
        JSONReport[Structured JSON Security Report]
        Explain[Human-Readable Remediation Evidence]
    end

    %% Flow Connections
    ClientLayer --> Gateway
    Gateway --> RateLimit --> Validator --> SizeGuard --> PreprocessingLayer
    Normalizer --> Hasher
    Normalizer --> ASTLexer

    ASTLexer --> ParallelEngine
    Tokenizer --> Transformer --> Head
    ASTParser --> SinkFinder --> TaintTracer
    Normalizer --> RuleMatcher --> SanitizerCheck

    Head --> EvidenceAgg
    TaintTracer --> EvidenceAgg
    SanitizerCheck --> EvidenceAgg

    EvidenceAgg --> ConfidenceCalib --> CWEMapper --> SeverityEngine
    SeverityEngine --> PersistenceLayer
    SeverityEngine --> OutputLayer
```

---

## 3. Machine Learning Pipeline Design

### 3.1 Base Model Selection: CodeBERT
* **Model:** `microsoft/codebert-base` (12-layer transformer, 768 hidden dimension, 12 attention heads, ~125M parameters).
* **Pre-training Objective:** Masked Language Modeling (MLM) and Bimodal dual-encoder pre-training across 6 programming languages (Python, Java, JavaScript, PHP, Ruby, Go).
* **Why CodeBERT over generic BERT:** CodeBERT tokenizes programming identifiers, operators, and syntax tokens natively (using Byte-Pair Encoding), retaining structural keywords that standard NLP tokenizers fragment into uninformative subwords.

### 3.2 Model Architectural Heads
```
Input Code Tokens: [CLS] def execute_query(user_input): ... [SEP]
                                ↓
                 CodeBERT Transformer Layers (1 to 12)
                                ↓
                 Pooled [CLS] Representation (h_CLS ∈ ℝ^768)
                                ↓
               Dropout (p = 0.2) + LayerNorm
                                ↓
                  Dense Linear Layer (768 → 256)
                                ↓
                     Activation: GELU / Tanh
                                ↓
         Classification Projection Layer (256 → Num_Classes)
                                ↓
             Softmax / Multi-Class Cross-Entropy Loss
```

### 3.3 Handling Class Imbalance
Vulnerability datasets are severely imbalanced (often 90–95% safe code, 5–10% vulnerable code). Naive training leads to models that predict "SAFE" for every input and achieve deceptive 95% accuracy.
* **Focal Loss / Weighted Cross-Entropy:**
  $$\mathcal{L} = - \sum_{c=1}^{C} w_c y_c \log(\hat{y}_c)$$
  where weights $w_c = \frac{N}{C \cdot N_c}$ invert class frequencies.
* **Threshold Calibration:** Tune the decision threshold on validation PR-curves to optimize for **F2-Score** or **Recall** (minimizing False Negatives, which are critical in cybersecurity).

### 3.4 Hardware Optimization Profile (6GB RTX 3050)
* **Mixed Precision:** Native PyTorch Automatic Mixed Precision (`torch.cuda.amp.autocast(dtype=torch.float16)`). Reduces GPU VRAM by ~50% and speeds up matrix multiplications on Tensor Cores.
* **Gradient Accumulation:** Micro-batch size of 8 or 16, accumulating gradients over 2–4 steps to achieve an effective batch size of 32 or 64 without out-of-memory (OOM) errors.
* **Dynamic Padding:** Pad sequences dynamically per micro-batch rather than globally padding to 512 tokens.

---

## 4. Static & AST Analysis Architecture

### 4.1 Why ML Alone Is Inadequate
1. **Adversarial Perturbations:** Modifying variable names, inserting dead code, or renaming functions can deceive transformer embeddings.
2. **Lack of Flow Understanding:** Transformers attend to token proximity and global attention; they do not construct rigid call graphs or control flow graphs (CFGs).
3. **Black-Box Uncertainty:** High model confidence without verifiable source-to-sink reachability creates developer distrust.

### 4.2 AST Structural Pipeline
1. **Parser Engine:** Language-specific parser (Python native `ast` module + `tree-sitter` for multi-language portability).
2. **Sensitive Sink Registry:**
   * SQLi: `cursor.execute()`, `session.execute()`, `raw()`
   * Command Injection: `os.system()`, `subprocess.Popen()`, `eval()`, `exec()`
   * Path Traversal: `open()`, `os.path.join()`, `pathlib.Path()`
   * Credentials: Variable assignments matching entropy thresholds or key patterns (`api_key = "..."`)
3. **Dataflow Taint Tracking (Simplified Intra-procedural):**
   * Identify untrusted sources (e.g., function arguments, `request.args`, `input()`).
   * Trace variable assignments and string concatenations leading into identified sinks.
   * Verify if sanitizers (e.g., parameterized queries, `shlex.quote()`, `os.path.abspath()`) intervene between source and sink.

---

## 5. Risk Fusion & Evidence Engine

The Risk Fusion Engine unifies probabilistic outputs from ML with deterministic findings from AST and Static Analysis:

| ML Verdict | Static / AST Finding | Fused Verdict | Final Severity | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| Vulnerable (p > 0.85) | Taint Path Confirmed | **CONFIRMED VULNERABLE** | **CRITICAL / HIGH** | Both semantic intent and structural dataflow confirm vulnerability. |
| Vulnerable (p > 0.80) | No Sinks Found | **SUSPICIOUS (LOW)** | **LOW / INFO** | Semantic pattern resembles vulnerability, but code lacks active exploitable sinks. High chance of false positive. |
| Safe (p < 0.20) | Taint Path Confirmed | **REVIEW REQUIRED** | **MEDIUM** | AST identified unescaped user input in sink; ML missed due to unseen coding style. Fallback on deterministic safety. |
| Safe (p < 0.20) | Clean / Sanitized | **SAFE** | **NONE** | Unanimous agreement between models. |

---

## 6. Data Pipeline & Anti-Leakage Protocol

### 6.1 The Data Leakage Problem in Code ML
Most existing software vulnerability research suffers from severe methodological flaws:
* **Repository Overlap:** Randomly splitting functions into 80% train / 20% test places different versions of the *same* function from the *same* repository into both sets. The model memorizes variable names and repo style rather than learning security flaws.
* **Code Clones:** Standard open-source libraries (e.g., SQLite, Linux kernel, OpenSSL) appear hundreds of times across GitHub.

### 6.2 VulnBERT Split Protocol
1. **Repository-Disjoint Splitting:** Partition datasets strictly by project/repository origin. All functions from Project $A$ must reside entirely in `train`, `validation`, or `test`.
2. **MinHash Near-Deduplication:** Run MinHash with Jaccard similarity threshold $\theta \ge 0.80$ to prune duplicate boilerplate or fork remnants.
3. **Label Normalization:** Map heterogeneous dataset labels to standard MITRE CWE identifiers.

---

## 7. REST API & Backend Architecture

Built using **FastAPI** for high-performance, asynchronous I/O:

### 7.1 Key Endpoints
* `POST /api/v1/scan`: Synchronous analysis for single code snippets (<500 lines).
* `POST /api/v1/batch-scan`: Asynchronous queueing for multi-file submissions.
* `GET /api/v1/results/{scan_id}`: Retrieve stored scan findings and evidence.
* `GET /api/v1/model`: Return active model metadata, checkpoint version, and supported CWEs.
* `GET /api/v1/health`: Readiness and liveness probes.

### 7.2 Security & Threat Model of the API
* **Zero Arbitrary Execution:** VulnBERT parses ASTs and runs static tokenizers; it **never** runs `eval()`, `exec()`, or executes user code on the host system.
* **Payload Size Constraints:** Enforced 1MB request ceiling to prevent memory-exhaustion DoS.
* **AST Parse Timeouts:** AST visitor loops are wrapped in execution timeouts (max 5.0 seconds) to prevent algorithmic complexity attacks (ReDoS or deeply nested AST bombs).
* **Zero Raw Code Storage:** The database stores `sha256(source_code)`, detected CWEs, line numbers, and confidence metrics—**not** proprietary raw code snippets.

---

## 8. Database Architecture (PostgreSQL)

```mermaid
erDiagram
    SCANS ||--o{ FINDINGS : contains
    FINDINGS }o--|| CWE_TAXONOMY : maps_to

    SCANS {
        uuid id PK
        timestamp created_at
        varchar code_hash
        varchar language
        int lines_of_code
        float total_latency_ms
        varchar client_ip_hash
    }

    FINDINGS {
        uuid id PK
        uuid scan_id FK
        varchar cwe_id FK
        varchar vulnerability_type
        float ml_confidence
        boolean ast_confirmed
        varchar severity
        jsonb evidence
        int start_line
        int end_line
    }

    CWE_TAXONOMY {
        varchar cwe_id PK
        varchar name
        varchar description
        varchar base_severity
        text remediation_guidance
    }
```

---

## 9. Containerization & Cloud Deployment Architecture

### 9.1 Container Architecture
* Multi-stage Dockerfile based on `python:3.11-slim`.
* Non-root user execution (`appuser:10001`).
* Local orchestration via `podman-compose` / `docker-compose`:
  * Service `api`: FastAPI application + PyTorch CPU/GPU inference.
  * Service `postgres`: PostgreSQL 16 persistent database.

### 9.2 Target AWS Cloud Architecture
```
Internet
   │
   ▼
[AWS Application Load Balancer]
   │ (HTTPS termination, AWS WAF rate-limiting)
   ▼
[Amazon ECS / Fargate Service]
 ┌───────────────────────────────────────────────┐
 │ Docker Container: FastAPI + PyTorch Runtime   │
 │ - Auto-scaling based on CPU / GPU utilization │
 └───────────────────────────────────────────────┘
   │                      │                │
   ▼                      ▼                ▼
[Amazon RDS]          [Amazon S3]     [Amazon CloudWatch]
PostgreSQL 16         Model Weights   Logs, Metrics, Alarms
Scan Metadata         & Datasets
```
