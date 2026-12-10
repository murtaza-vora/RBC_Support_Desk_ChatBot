"""
evaluate_rag.py — End-to-End Hybrid RAG Evaluation
==================================================

Matches the production backend exactly:
    • search_engine.py (BM25 + Dense FAISS + RRF + optional Cross-Encoder)
    • search_engine.py clean_retrieval() (calibrated similarity abstention)
    • generator.py (literal or grounded LLM mode)
    • metrics.py (Recall@K, MRR, NDCG@K, Answer F1, Grounding, Hallucination)
"""

import json
import statistics
from pathlib import Path

from src.evaluation.metrics import (
    answer_token_f1,
    compute_retrieval_metrics,
    detect_hallucination,
    evaluate_retrieval_hit,
    is_abstention,
)
from src.generation.generator import generate_answer
from src.retrieval.search_engine import (
    RbcRetriever,
    clean_retrieval,
    focus_context,
)


def evaluate_one(example, retriever: RbcRetriever, top_k: int, score_threshold: float):
    qid = example["id"]
    question = example["question"]
    gold = example.get("answer")
    gold_faq_ids = example.get("gold_faq_ids")
    q_type = example.get("type", "known")

    # Hybrid Retrieval + calibrated abstention filter
    retrieved = retriever.search(question, top_k=top_k)
    filtered = clean_retrieval(retrieved, score_threshold=score_threshold)
    filtered = focus_context(question, filtered)
    clean_chunks = [r["chunk"] for r in filtered]

    # Generation
    answer, details = generate_answer(question, clean_chunks)

    grounding_score = float(details.get("grounding_score", 0.0))
    overlap = float(details.get("context_overlap", 0.0))
    hallucinated = detect_hallucination(answer, clean_chunks, q_type)

    # Retrieval & Answer quality metrics (meaningful for known questions)
    if q_type == "known":
        ret_metrics = compute_retrieval_metrics(
            retrieved=retrieved,
            gold_answer=gold,
            gold_faq_ids=gold_faq_ids,
            k=top_k,
        )
        ans_f1 = answer_token_f1(answer, gold or "")
        ret_jaccard = evaluate_retrieval_hit(question, clean_chunks, gold or "")
    else:
        ret_metrics = {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
        ans_f1 = 0.0
        ret_jaccard = 0.0

    return {
        "id": qid,
        "type": q_type,
        "question": question,
        "gold_answer": gold,
        "rag_answer": answer,
        "abstained": is_abstention(answer),
        "retrieved": retrieved,
        "used_chunks": clean_chunks,
        "grounding_score": grounding_score,
        "context_overlap": overlap,
        "hallucinated": hallucinated,
        "recall_at_k": ret_metrics["recall_at_k"],
        "mrr": ret_metrics["mrr"],
        "ndcg_at_k": ret_metrics["ndcg_at_k"],
        "answer_f1": ans_f1,
        "retrieval_jaccard": ret_jaccard,
        "gen_mode": details.get("mode", "literal"),
        "fallback_used": details.get("fallback_used", False),
    }


def evaluate(
    eval_file: Path,
    output_file: Path,
    top_k: int = 5,
    score_threshold: float = 0.42,
):
    print("Loading hybrid retriever...")
    retriever = RbcRetriever()
    print("Retriever loaded.\n")

    with open(eval_file, "r", encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(examples)} evaluation examples.\n")

    results = [
        evaluate_one(ex, retriever, top_k=top_k, score_threshold=score_threshold)
        for ex in examples
    ]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    known = [r for r in results if r["type"] == "known"]
    unknown = [r for r in results if r["type"] == "unknown"]

    print("=== EVALUATION SUMMARY ===")
    if known:
        print(f"Known Recall@{top_k}:       {statistics.mean(r['recall_at_k'] for r in known):.3f}")
        print(f"Known MRR:               {statistics.mean(r['mrr'] for r in known):.3f}")
        print(f"Known NDCG@{top_k}:         {statistics.mean(r['ndcg_at_k'] for r in known):.3f}")
        print(f"Known Answer Token F1:   {statistics.mean(r['answer_f1'] for r in known):.3f}")
        print(f"Known Grounding Score:   {statistics.mean(r['grounding_score'] for r in known):.3f}")
        print(f"Known Hallucinations:    {sum(r['hallucinated'] for r in known)} / {len(known)}")
    if unknown:
        abstained = sum(r["abstained"] for r in unknown)
        print(f"Unknown Abstention Rate: {abstained} / {len(unknown)} ({abstained / len(unknown):.1%})")
        print(f"Unknown Hallucinations:  {sum(r['hallucinated'] for r in unknown)} / {len(unknown)}")
    print(f"Results saved to {output_file}\n")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=0.42)
    args = parser.parse_args()

    evaluate(
        Path(args.eval_file),
        Path(args.output_file),
        top_k=args.top_k,
        score_threshold=args.score_threshold,
    )
