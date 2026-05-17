"""BM25 sparse retrieval module."""

from typing import List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi

from .utils import ensure_nltk


def _tokenize(text: str) -> List[str]:
    """Tokenize text using NLTK word_tokenize, lowercased."""
    ensure_nltk()
    from nltk.tokenize import word_tokenize
    try:
        return word_tokenize(text.lower())
    except Exception:
        # Fallback to simple split if NLTK fails
        return text.lower().split()


def build_bm25_index(corpus: List[Dict[str, Any]]) -> Tuple[BM25Okapi, List[List[str]]]:
    """
    Build a BM25 index over the provided corpus.

    Returns (bm25, tokenized_corpus).
    """
    tokenized_corpus = [_tokenize(doc["text"]) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25, tokenized_corpus


def get_bm25_results(query: str, bm25: BM25Okapi, corpus: List[Dict[str, Any]],
                     top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Run a BM25 query and return top_k ranked results.

    Each result: {rank, score, id, title, snippet}.
    """
    tokens = _tokenize(query)
    scores = bm25.get_scores(tokens)
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = []
    for i, idx in enumerate(top_idx):
        doc = corpus[int(idx)]
        results.append({
            "rank": i + 1,
            "score": float(scores[int(idx)]),
            "id": doc["id"],
            "title": doc["title"],
            "snippet": doc["body_clean"][:600],
        })
    return results
