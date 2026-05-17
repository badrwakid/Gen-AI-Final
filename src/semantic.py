"""Semantic dense retrieval using sentence-transformers + FAISS."""

from typing import List, Dict, Any, Tuple
import numpy as np


def build_faiss_index(corpus: List[Dict[str, Any]],
                      model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                      batch_size: int = 64):
    """
    Encode the corpus and build a FAISS IndexFlatIP (inner product on normalized vectors).

    Returns (faiss_index, embeddings, model).
    """
    import faiss
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts = [doc["text"] for doc in corpus]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    faiss_index.add(embeddings)
    return faiss_index, embeddings, model


def get_semantic_results(query: str, faiss_index, corpus: List[Dict[str, Any]],
                         model, top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Run a semantic search using FAISS and return top_k results.

    Each result: {rank, score, id, title, snippet}.
    """
    q_emb = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, indices = faiss_index.search(q_emb, top_k)
    results = []
    for i in range(len(indices[0])):
        idx = int(indices[0][i])
        if idx < 0 or idx >= len(corpus):
            continue
        doc = corpus[idx]
        results.append({
            "rank": i + 1,
            "score": float(scores[0][i]),
            "id": doc["id"],
            "title": doc["title"],
            "snippet": doc["body_clean"][:600],
        })
    return results
