# ==============================================================================
# VulnBERT Phase 6: Production Inference Container
# ==============================================================================

FROM python:3.11-slim as base

# Security & Python Environment Configurations
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

# Install minimal OS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU and core ML inference dependencies
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
    "transformers>=4.40.0,<6.0.0" \
    "tokenizers>=0.19.0,<1.0.0" \
    "scikit-learn>=1.4.0,<2.0.0" \
    "numpy>=1.26.0,<3.0.0" \
    "scipy>=1.12.0,<2.0.0" \
    "joblib>=1.3.2" \
    "fastapi>=0.111.0,<1.0.0" \
    "uvicorn[standard]>=0.29.0,<1.0.0" \
    "pydantic>=2.7.0,<3.0.0" \
    "pydantic-settings>=2.2.1,<3.0.0" \
    "pandas>=2.2.0,<4.0.0" \
    "tree-sitter>=0.21.3" \
    "tree-sitter-languages>=1.10.2"

# Create unprivileged application user
RUN groupadd -g 1000 vulnbert && \
    useradd -u 1000 -g vulnbert -m -s /bin/bash vulnbert

# Copy application source code and modules
COPY --chown=vulnbert:vulnbert app/ /app/app/
COPY --chown=vulnbert:vulnbert ml/ /app/ml/
COPY --chown=vulnbert:vulnbert security/ /app/security/
COPY --chown=vulnbert:vulnbert configs/ /app/configs/

# Copy only the trained inference model artifacts
COPY --chown=vulnbert:vulnbert experiments/phase3/models/word_tfidf_linear_svm.joblib /app/experiments/phase3/models/word_tfidf_linear_svm.joblib
COPY --chown=vulnbert:vulnbert experiments/phase4/models/exp_f_full_fusion_word_random_forest.joblib /app/experiments/phase4/models/exp_f_full_fusion_word_random_forest.joblib
COPY --chown=vulnbert:vulnbert experiments/phase5/models/codebert_seed42_best/ /app/experiments/phase5/models/codebert_seed42_best/

# Switch to unprivileged user
USER vulnbert

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Entrypoint to start Uvicorn ASGI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
