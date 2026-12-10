# ============================================================
# Production / Hugging Face Spaces Container (FastAPI + Streamlit)
# ============================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    HF_HOME=/tmp/huggingface \
    DEPLOY_ENV=local \
    GEN_MODE=local \
    ENFORCE_GROUNDING=true

WORKDIR /app

# System dependencies for FAISS & PyTorch CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir \
        torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Pre-cache MiniLM embedding model (~90 MB) for instant startup
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"

# Copy application code and FAISS index
COPY . .
RUN chmod +x /app/start_hf.sh && mkdir -p /app/logs /tmp/huggingface && chmod -R 777 /app/logs /tmp/huggingface

# Hugging Face Spaces default port
EXPOSE 7860

CMD ["/app/start_hf.sh"]
