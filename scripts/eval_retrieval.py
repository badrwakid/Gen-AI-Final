"""CLI: build indices via src/ and evaluate BM25 / Semantic / Hybrid (RRF).

Implements the same **pseudo-qrels** protocol as `notebook.ipynb` (§5, §7, §8):
query = document title, relevant = that document's `question_id`, metrics at
**k = 10**.

**Course rubric:** Milestone **2** (MAP@10, MRR@10) and **3** (semantic + nDCG@10
comparison vs BM25) — reproducible outside the notebook for graders / CI.

Usage:
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --data-dir DataSet --num-queries 10
"""

import argparse
import os
import random
import sys
from typing import List, Dict, Any

import numpy as np

# Make the project root importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_and_preprocess_dataset, ensure_nltk
from src.bm25 import build_bm25_index, get_bm25_results
from src.semantic import build_faiss_index, get_semantic_results
from src.fusion import get_hybrid_results


def map_at_k(results_list, relevant_ids_list, k=10):
    aps = []
    for results, relevants in zip(results_list, relevant_ids_list):
        rel_set = set(relevants)
        if not rel_set:
            continue
        hits, score = 0, 0.0
        for i, r in enumerate(results[:k]):
            if r["id"] in rel_set:
                hits += 1
                score += hits / (i + 1)
        aps.append(score / min(len(rel_set), k) if hits > 0 else 0.0)
    return float(np.mean(aps)) if aps else 0.0


def mrr_at_k(results_list, relevant_ids_list, k=10):
    rrs = []
    for results, relevants in zip(results_list, relevant_ids_list):
        rel_set = set(relevants)
        rr = 0.0
        for i, r in enumerate(results[:k]):
            if r["id"] in rel_set:
                rr = 1.0 / (i + 1)
                break
        rrs.append(rr)
    return float(np.mean(rrs)) if rrs else 0.0


def _dcg(rels, k=10):
    rels = np.asarray(rels[:k], dtype=float)
    if rels.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rels.size + 2))
    return float(np.sum(rels * discounts))


def ndcg_at_k(results_list, relevant_ids_list, k=10):
    ndcgs = []
    for results, relevants in zip(results_list, relevant_ids_list):
        rel_set = set(relevants)
        rels = [1.0 if r["id"] in rel_set else 0.0 for r in results[:k]]
        ideal = sorted(rels, reverse=True)
        idcg = _dcg(ideal, k)
        ndcgs.append(_dcg(rels, k) / idcg if idcg > 0 else 0.0)
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="DataSet")
    parser.add_argument("--num-queries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    ai_path = os.path.join(args.data_dir, "top_ai_questions.json")
    ds_path = os.path.join(args.data_dir, "top_datascience_questions.json")

    ensure_nltk()
    print(f"[eval] Loading corpus from {args.data_dir} ...")
    corpus = load_and_preprocess_dataset(ai_path, ds_path)
    print(f"[eval] Corpus size: {len(corpus)}")

    print("[eval] Building BM25 ...")
    bm25, _ = build_bm25_index(corpus)
    print("[eval] Building FAISS ...")
    faiss_index, _, embed_model = build_faiss_index(corpus)

    random.seed(args.seed)
    sample_idx = random.sample(range(len(corpus)), k=min(args.num_queries, len(corpus)))
    queries = [corpus[i]["title"] for i in sample_idx]
    rels = [[corpus[i]["id"]] for i in sample_idx]

    bm = [get_bm25_results(q, bm25, corpus, top_k=args.top_k) for q in queries]
    sm = [get_semantic_results(q, faiss_index, corpus, embed_model, top_k=args.top_k) for q in queries]
    hb = [get_hybrid_results(q, bm25, faiss_index, corpus, embed_model, top_k=args.top_k) for q in queries]

    rows = []
    for name, results in (("BM25", bm), ("Semantic", sm), ("Hybrid (RRF)", hb)):
        rows.append((
            name,
            map_at_k(results, rels, args.top_k),
            mrr_at_k(results, rels, args.top_k),
            ndcg_at_k(results, rels, args.top_k),
        ))

    print()
    print(f"{'Retriever':<16} {'MAP@10':>8} {'MRR@10':>8} {'nDCG@10':>8}")
    print("-" * 44)
    for name, m, r, n in rows:
        print(f"{name:<16} {m:>8.4f} {r:>8.4f} {n:>8.4f}")
    print()
    print(f"(Pseudo-qrels: query=title, relevant=same question_id; n={len(queries)} queries)")


if __name__ == "__main__":
    main()
