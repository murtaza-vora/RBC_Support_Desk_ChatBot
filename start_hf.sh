#!/usr/bin/env bash
set -e

export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export DEPLOY_ENV=local
export RAG_BACKEND_URL="http://127.0.0.1:8000"

# Start FastAPI backend in background
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 &

# Wait briefly for FastAPI to bind
sleep 3

# Start Streamlit UI on Hugging Face Spaces default port (7860)
exec streamlit run src/frontend/chat_ui.py \
    --server.port=7860 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false
