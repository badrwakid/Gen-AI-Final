"""Hybrid RAG QA — source package."""

from .utils import load_and_preprocess_dataset, clean_html, ensure_nltk
from .bm25 import build_bm25_index, get_bm25_results
from .semantic import build_faiss_index, get_semantic_results
from .fusion import reciprocal_rank_fusion, get_hybrid_results
from .rag import load_llm, generate_answer, answer_question

__all__ = [
    "load_and_preprocess_dataset",
    "clean_html",
    "ensure_nltk",
    "build_bm25_index",
    "get_bm25_results",
    "build_faiss_index",
    "get_semantic_results",
    "reciprocal_rank_fusion",
    "get_hybrid_results",
    "load_llm",
    "generate_answer",
    "answer_question",
]
