"""
Hybrid Search Engine — Dense FAISS + BM25 (RRF) + Optional Cross-Encoder
------------------------------------------------------------------------

Modes:
    • Local (default)
        - SentenceTransformer encoder (auto-matched to FAISS dim: 384 or 768)
        - OR Local ONNX encoder (minilm_local.onnx, IR 10)

    • Cloud Run (production)
        - Cloud-safe ONNX encoder (minilm.onnx, IR ≤ 9)

Optional Cross-Encoder Reranking:
    USE_CROSS_ENCODER=true
    CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
"""

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

# Prevent macOS OpenMP / FAISS + PyTorch segfaults
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import faiss
import numpy as np
import pandas as pd

# ---------------------------------------------------------
# ENVIRONMENT MODE
# ---------------------------------------------------------
IS_CLOUD = os.getenv("DEPLOY_ENV", "").lower() == "cloud"
ENCODER_OVERRIDE = os.getenv("ENCODER_MODE", "").strip().lower()
USE_CROSS_ENCODER = os.getenv("USE_CROSS_ENCODER", "false").lower() == "true"
CROSS_ENCODER_MODEL = os.getenv(
    "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

if not IS_CLOUD:
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer
    except Exception:
        SentenceTransformer = None
        CrossEncoder = None
else:
    SentenceTransformer = None
    CrossEncoder = None


STOPWORDS = {
    "the", "is", "a", "to", "of", "and", "in", "for", "on", "by", "you",
    "your", "or", "we", "with", "at", "from", "as", "an", "it", "be", "are",
    "this", "that", "can", "if", "would", "will", "my", "i", "me", "do",
    "does", "how", "what", "when", "where", "why", "who",
}


def _tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def infer_topic_from_url(url: Optional[str]) -> str:
    """Derive a clean human-readable topic label from the FAQ URL path."""
    if not url or not isinstance(url, str):
        return "general"
    parts = [p for p in urlparse(url).path.strip("/").split("/") if p]
    if not parts:
        return "general"
    return parts[0].replace("-", " ").strip() or "general"


# ======================================================================
# LIGHTWEIGHT PURE-PYTHON BM25 (Okapi)
# ======================================================================
class BM25Index:
    """Fast, zero-dependency Okapi BM25 index over FAQ question + chunk text."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(doc) for doc in documents]
        self.n_docs = len(self.doc_tokens)
        self.doc_lens = [len(toks) for toks in self.doc_tokens]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0

        self.tf: List[Counter] = [Counter(toks) for toks in self.doc_tokens]
        df: Counter = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 30) -> List[tuple]:
        q_tokens = _tokenize(query)
        if not q_tokens or not self.n_docs:
            return []

        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, counts in enumerate(self.tf):
                freq = counts.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (
                    1.0 - self.b + self.b * (self.doc_lens[idx] / max(self.avgdl, 1e-9))
                )
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / denom

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0.0]


# ======================================================================
# HYBRID RETRIEVER (Dense FAISS + BM25 + RRF + Optional Cross-Encoder)
# ======================================================================
class RbcRetriever:
    def __init__(self):
        if IS_CLOUD:
            base_dir = Path("/app")
        else:
            base_dir = Path(__file__).resolve().parents[2]

        index_dir = base_dir / "data" / "index"

        self.index_path = index_dir / "rbc_faiss.index"
        self.meta_path = index_dir / "rbc_metadata.parquet"
        self.onnx_cloud = index_dir / "minilm.onnx"
        self.onnx_local = index_dir / "minilm_local.onnx"

        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing FAISS index: {self.index_path}")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Missing metadata file: {self.meta_path}")

        self.index = faiss.read_index(str(self.index_path))
        self.metadata = pd.read_parquet(self.meta_path)
        self.faiss_dim = self.index.d

        print(
            f"[Retriever] Loaded FAISS index "
            f"({self.index.ntotal} vectors, dim={self.faiss_dim})"
        )

        # Build BM25 lexical index over Question + Chunk
        bm25_corpus = [
            f"{q} {c}"
            for q, c in zip(
                self.metadata["question"].fillna(""),
                self.metadata["chunk"].fillna(""),
            )
        ]
        self.bm25 = BM25Index(bm25_corpus)
        print(f"[Retriever] Built BM25 index ({len(bm25_corpus)} docs)")

        # Optional Cross-Encoder reranker
        self.cross_encoder = None
        if USE_CROSS_ENCODER and CrossEncoder is not None:
            try:
                print(f"[Retriever] Loading Cross-Encoder: {CROSS_ENCODER_MODEL}")
                self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
                print("[Retriever] Cross-Encoder ready.")
            except Exception as e:
                print(f"[Retriever] Cross-Encoder unavailable ({e}); continuing with RRF.")

        # Select dense encoder
        if ENCODER_OVERRIDE:
            print(f"[Retriever] Manual override → {ENCODER_OVERRIDE}")
            self._apply_manual_override(ENCODER_OVERRIDE)
            return

        if IS_CLOUD:
            print("[Retriever] Cloud mode → minilm.onnx (Cloud-safe IR ≤ 9)")
            self._load_cloud_onnx()
        else:
            if self.onnx_local.exists():
                print("[Retriever] Local mode → minilm_local.onnx (IR 10)")
                self._load_local_onnx()
            else:
                print("[Retriever] Local mode → HF MiniLM")
                self._load_local_hf()

    # ==================================================================
    # ENCODER LOADERS
    # ==================================================================
    def _apply_manual_override(self, mode: str):
        mode = mode.lower()
        if mode == "minilm_local_onnx":
            self._load_local_onnx()
        elif mode == "minilm_cloud_onnx":
            self._load_cloud_onnx()
        elif mode == "minilm_hf":
            self._load_local_hf()
        else:
            raise ValueError(f"Unknown ENCODER_MODE override: {mode}")

    def _load_local_hf(self):
        if SentenceTransformer is None:
            raise RuntimeError("SentenceTransformer unavailable.")

        if self.faiss_dim == 768:
            model_name = "sentence-transformers/all-mpnet-base-v2"
            self.encoder_type = "mpnet_hf"
        elif self.faiss_dim == 384:
            model_name = "sentence-transformers/all-MiniLM-L6-v2"
            self.encoder_type = "minilm_hf"
        else:
            raise ValueError(
                f"Unsupported FAISS dim {self.faiss_dim} for local HF encoder."
            )

        print(f"[Retriever] Loading HF model: {model_name} (dim={self.faiss_dim})")
        self.model = SentenceTransformer(model_name, device="cpu")

        dim = self.model.encode(["test"], convert_to_numpy=True).shape[1]
        if dim != self.faiss_dim:
            raise ValueError(
                f"HF model dim {dim} != FAISS dim {self.faiss_dim} — rebuild FAISS."
            )

        print(f"[Retriever] Loaded {model_name}.")

    def _load_cloud_onnx(self):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        if not self.onnx_cloud.exists():
            raise FileNotFoundError(f"Cloud ONNX missing: {self.onnx_cloud}")

        onnx_dir = self.onnx_cloud.parent
        self.tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir), local_files_only=True)
        self.ort = ort.InferenceSession(str(self.onnx_cloud))
        self._check_onnx_dim()
        self.encoder_type = "minilm_cloud_onnx"
        print("[Retriever] Loaded Cloud ONNX MiniLM.")

    def _load_local_onnx(self):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        if not self.onnx_local.exists():
            raise FileNotFoundError(f"Local ONNX missing: {self.onnx_local}")

        onnx_dir = self.onnx_local.parent
        self.tokenizer = AutoTokenizer.from_pretrained(str(onnx_dir), local_files_only=True)
        self.ort = ort.InferenceSession(str(self.onnx_local))
        self._check_onnx_dim()
        self.encoder_type = "minilm_local_onnx"
        print("[Retriever] Loaded Local ONNX MiniLM.")

    def _check_onnx_dim(self):
        emb = self._encode_onnx("test")
        if emb.shape[1] != self.faiss_dim:
            raise ValueError(
                f"ONNX encoder dim {emb.shape[1]} != FAISS dim {self.faiss_dim}"
            )

    def _encode_onnx(self, text: str) -> np.ndarray:
        encoded = self.tokenizer(
            text,
            return_tensors="np",
            padding=True,
            truncation=True,
            max_length=256,
        )

        expected_inputs = {inp.name for inp in self.ort.get_inputs()}
        ort_inputs = {
            k: v.astype(np.int64) if hasattr(v, "astype") else v
            for k, v in encoded.items()
            if k in expected_inputs
        }

        out = self.ort.run(None, ort_inputs)[0]

        if out.ndim == 3:
            if "attention_mask" in encoded:
                mask = encoded["attention_mask"][..., None].astype(np.float32)
                summed = (out * mask).sum(axis=1)
                counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
                out = summed / counts
            else:
                out = out.mean(axis=1)

        out = out.astype(np.float32)
        if out.ndim == 1:
            out = np.expand_dims(out, 0)

        faiss.normalize_L2(out)
        return out

    def embed_query(self, text: str) -> np.ndarray:
        if self.encoder_type in {"minilm_cloud_onnx", "minilm_local_onnx"}:
            return self._encode_onnx(text)

        emb = self.model.encode([text], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(emb)
        return emb

    # ==================================================================
    # HYBRID SEARCH: Dense FAISS + BM25 fused via RRF (+ Optional Cross-Encoder)
    # ==================================================================
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        if not query or not query.strip():
            raise ValueError("Empty query")

        RECALL_K = min(30, self.index.ntotal)
        RRF_K = 60

        # 1. Dense FAISS retrieval
        q_emb = self.embed_query(query)
        distances, indices = self.index.search(q_emb, RECALL_K)

        dense_scores: Dict[int, float] = {}
        dense_ranks: Dict[int, int] = {}
        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
            if idx < 0:
                continue
            doc_id = int(idx)
            dense_scores[doc_id] = float(score)
            dense_ranks[doc_id] = rank

        # 2. Sparse BM25 retrieval
        bm25_hits = self.bm25.search(query, top_k=RECALL_K)
        bm25_scores: Dict[int, float] = {}
        bm25_ranks: Dict[int, int] = {}
        for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
            bm25_scores[doc_id] = float(score)
            bm25_ranks[doc_id] = rank

        # 3. Reciprocal Rank Fusion (RRF)
        candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        max_rrf = 2.0 / (RRF_K + 1)

        candidates = []
        for doc_id in candidate_ids:
            rrf = 0.0
            if doc_id in dense_ranks:
                rrf += 1.0 / (RRF_K + dense_ranks[doc_id])
            if doc_id in bm25_ranks:
                rrf += 1.0 / (RRF_K + bm25_ranks[doc_id])

            rrf_norm = min(1.0, rrf / max_rrf)
            dense_sim = dense_scores.get(doc_id, 0.0)
            # Blend calibrated dense similarity with RRF rank agreement
            final_score = float(max(0.0, min(1.0, 0.70 * dense_sim + 0.30 * rrf_norm)))

            row = self.metadata.iloc[doc_id]
            url = row.get("url")
            candidates.append({
                "doc_id": doc_id,
                "question": row.get("question", ""),
                "chunk": row.get("chunk", ""),
                "score": dense_sim,
                "bm25_score": bm25_scores.get(doc_id, 0.0),
                "rrf_score": float(rrf),
                "final_score": final_score,
                "topic": infer_topic_from_url(url),
                "url": url,
                "source": row.get("source"),
                "retrieved_at": row.get("retrieved_at"),
                "source_faq_index": int(row.get("source_faq_index", -1)),
            })

        candidates.sort(key=lambda x: x["final_score"], reverse=True)

        # 4. Optional Cross-Encoder reranking on top candidates
        if self.cross_encoder is not None and candidates:
            rerank_pool = candidates[: max(top_k * 2, 10)]
            pairs = [
                (query, f"{c['question']} {c['chunk']}")
                for c in rerank_pool
            ]
            ce_logits = self.cross_encoder.predict(pairs)
            for item, logit in zip(rerank_pool, ce_logits):
                ce_prob = float(1.0 / (1.0 + math.exp(-float(logit))))
                item["cross_encoder_score"] = ce_prob
                item["final_score"] = float(
                    max(0.0, min(1.0, 0.65 * ce_prob + 0.35 * item["score"]))
                )
            rerank_pool.sort(key=lambda x: x["final_score"], reverse=True)
            candidates = rerank_pool

        clipped = candidates[:top_k]
        if not clipped:
            return []

        if len(clipped) >= 2:
            avg = (clipped[0]["final_score"] + clipped[1]["final_score"]) / 2.0
        else:
            avg = clipped[0]["final_score"]

        for idx, r in enumerate(clipped, start=1):
            r["citation_id"] = idx
            r["confidence"] = float(avg)

        return clipped

    def pretty_print(self, query: str, top_k: int = 5):
        results = self.search(query, top_k)
        print(f"\nQuery: {query}\n")
        for r in results:
            print(
                f"{r['citation_id']}. [{r['topic']}] "
                f"final={r['final_score']:.4f} dense={r['score']:.4f} bm25={r['bm25_score']:.2f}"
            )
            print("   Q:", r["question"])
            print("   Chunk:", r["chunk"][:150], "...\n")


# ======================================================================
# SHARED POST-RETRIEVAL FILTERING
# ======================================================================
def clean_retrieval(
    results: List[Dict],
    score_threshold: float = 0.42,
    max_items: int = 3,
    score_margin: float = 0.08,
) -> List[Dict]:
    """
    Filter hybrid retrieval results so answers stay focused and on-point:
        • Require base cosine similarity >= score_threshold
        • Keep sibling chunks from the top-matching FAQ, or other chunks
          within `score_margin` of the top hit (capped at `max_items`).
    Reindexes citation_id sequentially (1..N) on the kept results.
    """
    if not results:
        return []

    ordered = sorted(results, key=lambda r: r.get("final_score", 0.0), reverse=True)
    top = ordered[0]
    if float(top.get("score", 0.0)) < score_threshold:
        return []

    top_final = float(top.get("final_score", 0.0))
    top_faq_idx = top.get("source_faq_index", -1)

    kept = []
    for r in ordered:
        base_score = float(r.get("score", 0.0))
        final_score = float(r.get("final_score", 0.0))
        chunk_text = r.get("chunk")
        if not isinstance(chunk_text, str) or not chunk_text.strip():
            continue
        if base_score < score_threshold:
            continue

        same_faq = top_faq_idx != -1 and r.get("source_faq_index") == top_faq_idx
        close_score = final_score >= (top_final - score_margin)

        if len(kept) == 0 or same_faq or close_score:
            item = dict(r)
            item["chunk"] = chunk_text.strip()
            kept.append(item)

        if len(kept) >= max_items:
            break

    for idx, item in enumerate(kept, start=1):
        item["citation_id"] = idx
    return kept


def focus_context(query: str, results: list) -> list:
    """
    Backwards-compatible hook (hardcoded 4-topic rules replaced by
    general-purpose BM25 + Dense RRF hybrid retrieval).
    """
    return results


if __name__ == "__main__":
    retriever = RbcRetriever()
    retriever.pretty_print("How do I report a lost credit card?")
