"""RAG pipeline: hybrid retrieval + flan-t5-base generation + citation hygiene."""

import re
import warnings
from typing import Any, Dict, List, Tuple

from .fusion import get_hybrid_results

# flan-t5-base uses n_positions=512; prompts longer than this truncate and often drop
# the final "Answer:" cue, which causes degenerate outputs (e.g. only "[Doc 4]").
RAG_MAX_INPUT_TOKENS = 512
RAG_TOKEN_BUDGET = 480  # stay under 512 after special tokens / rounding

RAG_PROMPT_TEMPLATE = (
    "Read the numbered passages (Source 1 … Source 5). Answer the question in "
    "2–4 complete sentences using those ideas. Write normal prose first; you may "
    "add optional citations like [Doc 1] or [Doc 2] only after you have explained "
    "— never reply with only citation markers.\n\n"
    "{context}\n\n"
    "Question: {query}\n\n"
    "Answer:"
)

CITATION_RE = re.compile(r"\[Doc (\d+)\]")


def _prose_word_count(text: str) -> int:
    """Count words after stripping citation tags — detects citation-only spam."""
    stripped = CITATION_RE.sub(" ", text)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    return len(re.findall(r"[A-Za-z0-9']+", stripped))


def _is_citation_only_spam(text: str, min_prose_words: int = 8) -> bool:
    return _prose_word_count(text) < min_prose_words


def _is_truncated_answer(text: str, max_words: int = 12) -> bool:
    """True when answer ends mid-word: last char is alphabetic and answer is very short."""
    stripped = text.strip()
    if not stripped:
        return False
    return stripped[-1].isalpha() and len(stripped.split()) < max_words


def _format_context_block(context_docs: List[Dict[str, Any]], max_chars_per_doc: int) -> str:
    """Numbered passages without '[Doc n]' prefixes (reduces citation echoing)."""
    parts = []
    for i, d in enumerate(context_docs[:5]):
        title = (d.get("title") or "")[:180]
        body = d.get("snippet") or (d.get("body_clean") or "")[: max_chars_per_doc * 2]
        snip = (body or "")[:max_chars_per_doc]
        parts.append(f"Source {i + 1} | {title}\n{snip}")
    return "\n\n".join(parts)


def _prompt_token_len(tokenizer, text: str) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return len(tokenizer.encode(text, add_special_tokens=True))


def _build_prompt(
    query: str,
    context_docs: List[Dict[str, Any]],
    tokenizer,
) -> str:
    """Fit prompt to encoder length budget (critical for flan-t5-base)."""
    q = (query or "").strip()
    max_chars = 340
    while max_chars >= 100:
        context = _format_context_block(context_docs, max_chars_per_doc=max_chars)
        prompt = RAG_PROMPT_TEMPLATE.format(query=q, context=context)
        if _prompt_token_len(tokenizer, prompt) <= RAG_TOKEN_BUDGET:
            return prompt
        max_chars -= 35
    context = _format_context_block(context_docs, max_chars_per_doc=100)
    prompt = RAG_PROMPT_TEMPLATE.format(query=q, context=context)
    return prompt


def _build_fallback_prompt(
    query: str,
    context_docs: List[Dict[str, Any]],
    _tokenizer=None,
) -> str:
    """Short single-passage prompt when full RAG prompt still misbehaves."""
    q = (query or "").strip()
    if not context_docs:
        return f"Answer in two clear sentences.\n\nQuestion: {q}\n\nAnswer:"
    snip = (context_docs[0].get("snippet") or "")[:480]
    return (
        "Answer in two clear sentences using only the passage.\n\n"
        f"Passage:\n{snip}\n\n"
        f"Question: {q}\n\n"
        "Answer:"
    )


def _build_ungrounded_prompt(
    query: str,
    _context_docs=None,
    _tokenizer=None,
) -> str:
    """Last resort: short parametric answer (debug flags this path)."""
    q = (query or "").strip()
    return (
        "Give a short, correct explanation (2–3 sentences) for a student.\n\n"
        f"Topic: {q}\n\n"
        "Answer:"
    )


def load_llm(model_name: str = "google/flan-t5-base") -> Tuple:
    """Load a HuggingFace seq2seq LM (flan-t5-base by default) and its tokenizer."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    llm = llm.to(device)
    llm.eval()
    return tokenizer, llm


def apply_citation_hygiene(
    answer: str, num_docs: int
) -> Tuple[str, Dict[str, Any]]:
    """
    Drop [Doc N] tags where N is out of range; keep in-range tags and all other text.
    """
    dropped, kept = [], []

    def _sub(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= num_docs:
            kept.append(n)
            return m.group(0)
        dropped.append(n)
        return ""

    cleaned = CITATION_RE.sub(_sub, answer)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, {
        "dropped_citations": sorted(set(dropped)),
        "kept_citations": list(dict.fromkeys(kept)),
    }


def generate_answer(
    query: str,
    context_docs: List[Dict[str, Any]],
    tokenizer,
    llm,
    *,
    prompt_builder=_build_prompt,
    max_new_tokens: int = 180,
    num_beams: int = 4,
    repetition_penalty: float = 1.15,
    min_new_tokens: int = 12,
) -> str:
    """Generate an answer with flan-t5 conditioned on retrieved documents."""
    import torch

    prompt = prompt_builder(query, context_docs, tokenizer)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=RAG_MAX_INPUT_TOKENS,
        truncation=True,
    )
    inputs = {k: v.to(llm.device) for k, v in inputs.items()}
    gen_kw: Dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        repetition_penalty=repetition_penalty,
        min_new_tokens=min_new_tokens,
        do_sample=False,
        early_stopping=True,
    )
    with torch.no_grad():
        outputs = llm.generate(**inputs, **gen_kw)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def answer_question(
    query: str,
    bm25,
    faiss_index,
    corpus: List[Dict[str, Any]],
    model,
    tokenizer,
    llm,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Full RAG pipeline: hybrid retrieval -> LLM answer with citation hygiene."""
    import time

    debug: Dict[str, Any] = {}

    t0 = time.time()
    docs = get_hybrid_results(query, bm25, faiss_index, corpus, model, top_k=top_k)
    debug["retrieve_ms"] = int((time.time() - t0) * 1000)

    pass_labels: List[str] = []

    def _run_generate(label: str, **kw) -> str:
        t_gen = time.time()
        raw = generate_answer(query, docs, tokenizer, llm, **kw)
        pass_labels.append(label)
        debug["generate_ms"] = debug.get("generate_ms", 0) + int((time.time() - t_gen) * 1000)
        debug["generate_pass"] = " + ".join(pass_labels)
        return raw

    raw_answer = _run_generate(
        "primary",
        max_new_tokens=180,
        num_beams=4,
        repetition_penalty=1.15,
    )
    cleaned, hyg = apply_citation_hygiene(raw_answer, num_docs=len(docs))

    if _is_citation_only_spam(cleaned) or _is_truncated_answer(cleaned):
        raw_answer = _run_generate(
            "primary+retry",
            max_new_tokens=160,
            num_beams=2,
            repetition_penalty=1.28,
            min_new_tokens=16,
        )
        cleaned, hyg = apply_citation_hygiene(raw_answer, num_docs=len(docs))

    if _is_citation_only_spam(cleaned) or _is_truncated_answer(cleaned):
        raw_answer = _run_generate(
            "fallback-passage",
            prompt_builder=_build_fallback_prompt,
            max_new_tokens=120,
            num_beams=1,
            repetition_penalty=1.02,
            min_new_tokens=14,
        )
        cleaned, hyg = apply_citation_hygiene(raw_answer, num_docs=len(docs))

    if _is_citation_only_spam(cleaned) or _is_truncated_answer(cleaned):
        raw_answer = _run_generate(
            "fallback-ungrounded",
            prompt_builder=_build_ungrounded_prompt,
            max_new_tokens=100,
            num_beams=1,
            repetition_penalty=1.05,
            min_new_tokens=12,
        )
        cleaned, hyg = apply_citation_hygiene(raw_answer, num_docs=len(docs))

    debug.update(hyg)
    debug["raw_answer"] = raw_answer
    debug["prompt_tokens_estimate"] = _prompt_token_len(
        tokenizer, _build_prompt(query, docs, tokenizer)
    )

    if not cleaned:
        cleaned = (raw_answer or "").strip() or (
            "No answer was produced. Try a shorter question or check that documents "
            "were retrieved."
        )
        debug["citation_spam_blocked"] = False
    elif _is_citation_only_spam(cleaned) or _is_truncated_answer(cleaned):
        cleaned = (
            "**The model did not return usable prose** (only citation markers or a "
            "truncated fragment). Try again, use a shorter question, or run on a "
            "**GPU** / larger model (`flan-t5-large`). "
            "Retrieved sources are still listed below."
        )
        debug["citation_spam_blocked"] = True
    else:
        debug["citation_spam_blocked"] = False

    citations = [f"[Doc {i + 1}] {d['title']} (ID: {d['id']})" for i, d in enumerate(docs)]
    return {
        "query": query,
        "answer": cleaned,
        "citations": citations,
        "retrieved_docs": docs,
        "debug": debug,
    }
