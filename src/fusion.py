"""Hybrid fusion of BM25 + semantic retrieval via Reciprocal Rank Fusion (RRF)."""

from typing import List, Dict, Any

from .bm25 import get_bm25_results
from .semantic import get_semantic_results


def reciprocal_rank_fusion(bm25_results: List[Dict[str, Any]],
                           semantic_results: List[Dict[str, Any]],
                           k: int = 60) -> Dict[Any, float]:
    """
    Combine ranked lists using Reciprocal Rank Fusion.

    Score(d) = sum over rankers of 1 / (k + rank_d).
    Returns doc_id -> fused RRF score (higher is better).
    """
    scores: Dict[Any, float] = {}
    for r in bm25_results:
        scores[r["id"]] = scores.get(r["id"], 0.0) + 1.0 / (k + r["rank"])
    for r in semantic_results:
        scores[r["id"]] = scores.get(r["id"], 0.0) + 1.0 / (k + r["rank"])
    return scores


def get_hybrid_results(query: str, bm25, faiss_index, corpus: List[Dict[str, Any]],
                       model, top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Full hybrid retrieval: pull 2*top_k from each retriever, fuse via RRF, return top_k.
    """
    bm25_r = get_bm25_results(query, bm25, corpus, top_k=top_k * 2)
    sem_r = get_semantic_results(query, faiss_index, corpus, model, top_k=top_k * 2)
    fused_scores = reciprocal_rank_fusion(bm25_r, sem_r)
    fused_ids = sorted(fused_scores, key=lambda d: fused_scores[d], reverse=True)[:top_k]

    id_to_doc = {d["id"]: d for d in corpus}
    results = []
    for i, fid in enumerate(fused_ids):
        if fid in id_to_doc:
            d = id_to_doc[fid]
            results.append({
                "rank": i + 1,
                "id": fid,
                "title": d["title"],
                "snippet": d["body_clean"][:600],
                "fused_score": float(fused_scores[fid]),
            })
    return results
