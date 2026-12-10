"""
metrics.py — Retrieval & Generation Evaluation Metrics
---------------------------------------------------------
Provides consistent evaluation utilities for:
    • Retrieval ranking metrics: Recall@K, MRR, NDCG@K
    • Answer quality: Token F1 & retrieval token-overlap
    • Grounding & Hallucination detection (aligned with generator.py)
"""

import math
import re
from typing import Dict, List, Optional, Sequence

from src.generation.generator import (
    grounding_details as _grounding_details_core,
    is_abstention as _is_abstention_core,
    is_grounded as _is_grounded_core,
)


# =========================================================
# TOKENIZATION UTILS
# =========================================================
STOPWORDS = {
    "the", "is", "a", "to", "of", "and", "in", "for", "on",
    "by", "you", "your", "or", "we", "with", "at", "from",
    "as", "an", "it", "be", "are", "this", "that", "can",
}


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


# =========================================================
# RETRIEVAL RANKING METRICS (Recall@K, MRR, NDCG@K)
# =========================================================
def _chunk_relevance(
    retrieved_item: Dict,
    gold_answer: Optional[str] = None,
    gold_faq_ids: Optional[Sequence[int]] = None,
) -> float:
    """
    Compute graded relevance in [0.0, 1.0] for a retrieved result.
    Uses exact FAQ ID matching if gold_faq_ids is provided, otherwise
    uses gold-answer token recall against the retrieved question + chunk.
    """
    if gold_faq_ids:
        faq_idx = retrieved_item.get("source_faq_index")
        return 1.0 if faq_idx in set(gold_faq_ids) else 0.0

    if not gold_answer:
        return 0.0

    gold_tokens = set(tokenize(gold_answer))
    if not gold_tokens:
        return 0.0

    text = f"{retrieved_item.get('question', '')} {retrieved_item.get('chunk', '')}"
    ctx_tokens = set(tokenize(text))
    return len(gold_tokens & ctx_tokens) / len(gold_tokens)


def compute_retrieval_metrics(
    retrieved: List[Dict],
    gold_answer: Optional[str] = None,
    gold_faq_ids: Optional[Sequence[int]] = None,
    k: int = 5,
    hit_threshold: float = 0.25,
) -> Dict[str, float]:
    """
    Compute Recall@K, MRR, and NDCG@K for a single query.
    """
    top_items = retrieved[:k]
    if not top_items or (not gold_answer and not gold_faq_ids):
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    rels = [
        _chunk_relevance(item, gold_answer=gold_answer, gold_faq_ids=gold_faq_ids)
        for item in top_items
    ]

    # Binary hit for Recall@K and MRR
    binary_hits = [1 if r >= hit_threshold else 0 for r in rels]
    recall_at_k = 1.0 if any(binary_hits) else 0.0

    mrr = 0.0
    for rank, hit in enumerate(binary_hits, start=1):
        if hit:
            mrr = 1.0 / rank
            break

    # Graded NDCG@K
    dcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(rels, start=1)
    )
    ideal_rels = sorted(rels, reverse=True)
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    ndcg_at_k = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall_at_k": float(recall_at_k),
        "mrr": float(mrr),
        "ndcg_at_k": float(ndcg_at_k),
    }


def evaluate_retrieval_hit(
    question: str, retrieved_chunks: List[str], gold_answer: str
) -> float:
    """Jaccard token overlap between gold answer and retrieved chunks."""
    if not gold_answer or not retrieved_chunks:
        return 0.0

    gold_tokens = set(tokenize(gold_answer))
    ctx_tokens = set(tokenize(" ".join(retrieved_chunks)))
    if not gold_tokens or not ctx_tokens:
        return 0.0

    return len(gold_tokens & ctx_tokens) / max(1, len(gold_tokens | ctx_tokens))


def answer_token_f1(predicted: str, gold: str) -> float:
    """Token-level F1 between predicted answer and gold reference answer."""
    if not predicted or not gold:
        return 0.0
    pred_tokens = set(tokenize(predicted))
    gold_tokens = set(tokenize(gold))
    if not pred_tokens or not gold_tokens:
        return 0.0
    overlap = len(pred_tokens & gold_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


# =========================================================
# ABSTENTION, GROUNDING & HALLUCINATION DETECTION
# =========================================================
def _normalize_idk(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[^a-z\s]", "", text.lower())
    return " ".join(cleaned.split())


def is_abstention(answer: str) -> bool:
    return _is_abstention_core(answer)


def is_grounded(answer: str, chunks: List[str]) -> bool:
    return _is_grounded_core(answer, chunks)


def evaluate_grounding(answer: str, chunks: List[str]) -> Dict:
    return _grounding_details_core(answer, chunks)


def detect_hallucination(answer: str, chunks: List[str], q_type: str) -> bool:
    """
    unknown: MUST abstain (I don't know / contact RBC Customer Service agent).
    known:   MUST be grounded in retrieved chunks.
    """
    if q_type == "unknown":
        return not _is_abstention_core(answer)
    return not _is_grounded_core(answer, chunks)
