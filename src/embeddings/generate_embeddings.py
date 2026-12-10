"""
generate_embeddings.py
-------------------------------------------------------
Embedding Generator (MiniLM Upgrade)

Purpose:
    • Generate embeddings using all-MiniLM-L6-v2 (384-dim)
    • Uses CHUNK-ONLY text + light category hint
    • Prevents topic collisions ('lost card' ↔ 'fraud')
    • Produces Cloud-Run–compatible embeddings
    • Saves:
          - rbc_embeddings.npy
          - rbc_metadata.parquet

This script is executed LOCALLY or in COLAB (Phase 3),
NOT inside Cloud Run.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from sentence_transformers import SentenceTransformer


# -------------------------------------------------------
# CLOUD / LOCAL PATH RESOLUTION (unified)
# -------------------------------------------------------
IS_CLOUD = os.getenv("DEPLOY_ENV", "").lower() == "cloud"

if IS_CLOUD:
    # Cloud Run always mounts repo to /app
    PROJECT_ROOT = Path("/app")
else:
    # Local/Colab: go 2 directories up from this file
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_INDEX = PROJECT_ROOT / "data" / "index"
DATA_INDEX.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------
# MODEL: MiniLM (Cloud-Run compatible)
# -------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS_PATH = DATA_PROCESSED / "rbc_faq_chunks.parquet"


# -------------------------------------------------------
# EMBEDDING TEXT BUILDER (Question + Answer)
# -------------------------------------------------------
def build_embedding_text(question: str, chunk: str) -> str:
    """
    Combine FAQ question and answer chunk so short answers
    retain full subject context during dense retrieval.
    """
    q = str(question or "").strip()
    c = str(chunk or "").strip()
    if q:
        return f"Question: {q}\nAnswer: {c}"
    return c


# -------------------------------------------------------
# MAIN: Generate Embeddings
# -------------------------------------------------------
def generate_embeddings():
    print("\n===============================================")
    print("   Generating MiniLM Embeddings (Question + Answer)")
    print("===============================================\n")

    input_path = CHUNKS_PATH if CHUNKS_PATH.exists() else (DATA_INDEX / "rbc_metadata.parquet")
    print(f"Loading chunked FAQ dataset: {input_path}")
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} chunks")

    # ---------------------------------------------------
    # Build embedding text (Question + Answer)
    # ---------------------------------------------------
    df["embedding_text"] = [
        build_embedding_text(q, c)
        for q, c in zip(df["question"].fillna(""), df["chunk"].fillna(""))
    ]

    print("\nSample embedding_text:")
    print(df["embedding_text"].iloc[0][:200], "...\n")

    # ---------------------------------------------------
    # Load MiniLM model
    # ---------------------------------------------------
    print(f"Loading MiniLM embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # ---------------------------------------------------
    # Generate embeddings
    # ---------------------------------------------------
    print("Generating embeddings...\n")

    embeddings = model.encode(
        df["embedding_text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    print(f"\nEmbeddings shape (expect 384 dim): {embeddings.shape}\n")

    # ---------------------------------------------------
    # Save embeddings
    # ---------------------------------------------------
    emb_path = DATA_INDEX / "rbc_embeddings.npy"
    np.save(emb_path, embeddings)
    print(f"Saved embeddings → {emb_path}")

    # ---------------------------------------------------
    # Save metadata
    # ---------------------------------------------------
    metadata_cols = [
        "question",
        "chunk",
        "source_faq_index",
        "url",
        "source",
        "retrieved_at",
    ]

    metadata_cols = [c for c in metadata_cols if c in df.columns]
    metadata = df[metadata_cols].copy()

    meta_path = DATA_INDEX / "rbc_metadata.parquet"
    metadata.to_parquet(meta_path, index=False)

    print(f"✓ Saved metadata → {meta_path}")
    print("\nEmbedding generation complete.\n")


# -------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------
if __name__ == "__main__":
    generate_embeddings()
