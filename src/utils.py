"""Utility functions for Hybrid RAG QA system: data loading and HTML cleaning."""

import json
import os
from typing import List, Dict, Any
from bs4 import BeautifulSoup


def clean_html(html_text: str) -> str:
    """Strip HTML tags and return clean text using BeautifulSoup."""
    if html_text is None:
        return ""
    if not isinstance(html_text, str):
        html_text = str(html_text)
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        text = soup.get_text(separator=" ")
    except Exception:
        text = html_text
    # collapse whitespace
    text = " ".join(text.split())
    return text.strip()


def _load_json_file(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        # Some Stack Exchange dumps wrap items under "items"
        for key in ("items", "questions", "data"):
            if key in data and isinstance(data[key], list):
                return data[key]
        # If single dict with id/title etc., wrap into list
        return [data]
    return data


def load_and_preprocess_dataset(ai_path: str, ds_path: str) -> List[Dict[str, Any]]:
    """
    Load both Stack Exchange JSON files and produce a unified corpus list.

    Each corpus entry has:
        - id: int (question_id)
        - title: str
        - body_clean: str (HTML stripped)
        - tags: str (space-joined)
        - text: str (title + body + tags concatenated for indexing)
        - score, view_count, is_answered, answer_count, link (if present)

    Raises:
        FileNotFoundError: if neither input file exists.
        RuntimeError: if both files exist but yield zero documents.
    """
    corpus: List[Dict[str, Any]] = []
    seen_ids = set()

    missing = [p for p in (ai_path, ds_path) if not os.path.exists(p)]
    if len(missing) == 2:
        raise FileNotFoundError(
            "Could not find either dataset file. Expected JSONs at:\n"
            f"  - {ai_path}\n  - {ds_path}\n"
            "Set DATA_DIR or pass explicit paths to load_and_preprocess_dataset()."
        )

    for path in (ai_path, ds_path):
        if not os.path.exists(path):
            print(f"[utils] WARNING: file not found: {path}")
            continue
        items = _load_json_file(path)
        for item in items:
            qid = item.get("question_id")
            if qid is None:
                continue
            if qid in seen_ids:
                continue
            seen_ids.add(qid)

            title = item.get("title", "") or ""
            body_raw = item.get("body", "") or ""
            body_clean = clean_html(body_raw)

            tags = item.get("tags", []) or []
            if isinstance(tags, list):
                tags_str = " ".join(str(t) for t in tags)
            else:
                tags_str = str(tags)

            text = f"{title} {body_clean} {tags_str}".strip()

            corpus.append({
                "id": int(qid),
                "title": title,
                "body_clean": body_clean,
                "tags": tags_str,
                "text": text,
                "score": item.get("score", 0),
                "view_count": item.get("view_count", 0),
                "is_answered": item.get("is_answered", False),
                "answer_count": item.get("answer_count", 0),
                "link": item.get("link", ""),
            })

    if not corpus:
        raise RuntimeError(
            "Loaded 0 documents from both dataset files. The JSON files exist "
            "but contained no usable items (missing question_id?). "
            f"Inspected: {ai_path}, {ds_path}"
        )

    return corpus


def ensure_nltk():
    """Ensure NLTK punkt tokenizer is available (downloads if missing)."""
    import nltk
    for pkg in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
