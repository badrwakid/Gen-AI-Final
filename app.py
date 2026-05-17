"""
Standalone Gradio app for the Hybrid RAG QA system.

Usage:
    python app.py

Loads the dataset, builds BM25 + FAISS indices, loads flan-t5-base,
and launches a Gradio Blocks UI (default port 7860, or next free port).
"""

import inspect
import os
import sys
import time
from typing import Optional

# Make sure local src/ is importable when run from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_and_preprocess_dataset, ensure_nltk
from src.bm25 import build_bm25_index
from src.semantic import build_faiss_index
from src.rag import load_llm, answer_question


DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(__file__), "DataSet"))
AI_PATH = os.path.join(DATA_DIR, "top_ai_questions.json")
DS_PATH = os.path.join(DATA_DIR, "top_datascience_questions.json")

# Static hero (Gradio 6: theme + css go on launch(); see main()).
HERO_HTML = """
<div class="rag-hero-wrap">
  <p class="rag-eyebrow">Hybrid retrieval · Generative QA</p>
  <h1 class="rag-title">Hybrid RAG QA</h1>
  <p class="rag-lead">
    Questions on <strong>AI</strong> and <strong>data science</strong> —
    <span class="rag-lead-muted">BM25 + dense embeddings, reciprocal rank fusion, FLAN-T5 answers, citation hygiene.</span>
  </p>
  <div class="rag-pills" role="list" aria-label="Pipeline">
    <span class="rag-pill rag-pill-sparse" role="listitem">Sparse · BM25</span>
    <span class="rag-pill rag-pill-dense" role="listitem">Dense · MiniLM</span>
    <span class="rag-pill rag-pill-fuse" role="listitem">RRF fusion</span>
    <span class="rag-pill rag-pill-gen" role="listitem">FLAN-T5</span>
  </div>
</div>
"""

APP_CSS = """
/* Page backdrop (Gradio 6 shell) */
.gradio-container {
  max-width: 52rem !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding-top: 0.5rem !important;
  padding-bottom: 2rem !important;
}

.rag-hero-wrap {
  text-align: center;
  padding: 1.75rem 1rem 1.25rem;
  margin-bottom: 0.25rem;
  border-radius: 1.25rem;
  background: linear-gradient(145deg, rgba(99, 102, 241, 0.12) 0%, rgba(20, 184, 166, 0.1) 50%, rgba(99, 102, 241, 0.06) 100%);
  border: 1px solid rgba(99, 102, 241, 0.18);
  box-shadow: 0 8px 32px rgba(15, 23, 42, 0.06);
}
.rag-eyebrow {
  font-size: 0.72rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  font-weight: 600;
  color: var(--body-text-color-subdued, #64748b);
  margin: 0 0 0.5rem;
}
.rag-title {
  font-size: clamp(1.65rem, 4vw, 2.15rem);
  font-weight: 700;
  letter-spacing: -0.03em;
  margin: 0 0 0.65rem;
  line-height: 1.15;
  background: linear-gradient(110deg, #4338ca 0%, #0d9488 55%, #6366f1 100%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}
.rag-lead {
  font-size: 1rem;
  line-height: 1.55;
  color: var(--body-text-color, #334155);
  max-width: 38rem;
  margin: 0 auto 1rem;
}
.rag-lead-muted { opacity: 0.92; font-weight: 400; }
.rag-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  justify-content: center;
  margin: 0;
}
.rag-pill {
  display: inline-block;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.28rem 0.65rem;
  border-radius: 999px;
  border: 1px solid transparent;
  letter-spacing: 0.01em;
}
.rag-pill-sparse { background: rgba(99, 102, 241, 0.14); color: #4338ca; border-color: rgba(99, 102, 241, 0.25); }
.rag-pill-dense { background: rgba(13, 148, 136, 0.14); color: #0f766e; border-color: rgba(13, 148, 136, 0.28); }
.rag-pill-fuse { background: rgba(59, 130, 246, 0.12); color: #1d4ed8; border-color: rgba(59, 130, 246, 0.22); }
.rag-pill-gen { background: rgba(244, 63, 94, 0.1); color: #be123c; border-color: rgba(244, 63, 94, 0.2); }

/* Query + examples panel */
.rag-query-shell {
  margin-top: 0.5rem !important;
  border-radius: 1rem !important;
  border: 1px solid rgba(148, 163, 184, 0.35) !important;
  box-shadow: 0 4px 20px rgba(15, 23, 42, 0.05) !important;
}
.rag-query-row { align-items: stretch !important; gap: 0.75rem !important; }
.rag-query-row button { align-self: stretch; }

/* Answer + secondary panels */
.rag-output-shell {
  margin-top: 1rem !important;
  border-radius: 1rem !important;
}
.rag-output-shell .prose, .rag-output-shell .markdown {
  font-size: 1.02rem;
  line-height: 1.65;
}

/* Sources snippets */
.rag-sources-wrap details { border-radius: 0.75rem; }

/* Inline loading banner (QA generator first yield) */
.rag-loading-host { min-height: 2.5rem; margin-bottom: 0.35rem; }
.rag-loading-banner {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  padding: 0.55rem 0.85rem;
  border-radius: 0.65rem;
  background: rgba(99, 102, 241, 0.1);
  border: 1px solid rgba(99, 102, 241, 0.25);
  font-size: 0.95rem;
  font-weight: 600;
  color: #4338ca;
}
.rag-loading--idle { display: none !important; }
.rag-spinner {
  width: 1.1rem;
  height: 1.1rem;
  border: 2.5px solid rgba(99, 102, 241, 0.2);
  border-top-color: #4338ca;
  border-radius: 50%;
  animation: rag-spin 0.7s linear infinite;
  flex-shrink: 0;
}
@keyframes rag-spin { to { transform: rotate(360deg); } }
"""


def _app_theme(gr):
    """Indigo / teal Soft theme tuned for this demo (Gradio 6 launch)."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.teal,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        spacing_size=gr.themes.sizes.spacing_md,
        font=(
            gr.themes.GoogleFont("Plus Jakarta Sans"),
            "ui-sans-serif",
            "system-ui",
            "sans-serif",
        ),
        font_mono=(
            gr.themes.GoogleFont("IBM Plex Mono"),
            "ui-monospace",
            "monospace",
        ),
    )


def _split_visual_kwargs(gr):
    """
    Gradio 6+: theme and css belong on launch().
    Gradio 4.x: theme and css belong on Blocks() — launch() does not accept them,
    so passing only to launch silently drops styling (plain default UI).
    """
    launch_sig = inspect.signature(gr.Blocks.launch).parameters
    blocks_sig = inspect.signature(gr.Blocks.__init__).parameters
    launch_kw: dict = {}
    blocks_kw: dict = {}
    theme_obj = _app_theme(gr)
    if "theme" in launch_sig:
        launch_kw["theme"] = theme_obj
    elif "theme" in blocks_sig:
        blocks_kw["theme"] = theme_obj
    if "css" in launch_sig:
        launch_kw["css"] = APP_CSS
    elif "css" in blocks_sig:
        blocks_kw["css"] = APP_CSS
    return blocks_kw, launch_kw


def build_system():
    print("[app] Ensuring NLTK resources...")
    ensure_nltk()

    print(f"[app] Loading dataset from {DATA_DIR} ...")
    corpus = load_and_preprocess_dataset(AI_PATH, DS_PATH)
    print(f"[app] Loaded {len(corpus)} documents.")

    print("[app] Building BM25 index ...")
    t0 = time.time()
    bm25, _ = build_bm25_index(corpus)
    print(f"[app] BM25 index built in {time.time()-t0:.2f}s")

    print("[app] Building FAISS semantic index ...")
    t0 = time.time()
    faiss_index, _, embed_model = build_faiss_index(corpus)
    print(f"[app] FAISS index built in {time.time()-t0:.2f}s")

    print("[app] Loading flan-t5-base LLM ...")
    tokenizer, llm = load_llm("google/flan-t5-base")
    print("[app] LLM ready.")

    return corpus, bm25, faiss_index, embed_model, tokenizer, llm


def _format_sources_md(docs):
    if not docs:
        return "_No documents retrieved._"
    lines = []
    for d in docs:
        score = d.get("score") or d.get("fused_score") or ""
        score_s = f"  ·  fused_score={float(score):.4f}" if score else ""
        lines.append(
            f"**Rank {d['rank']} · {d['title']}** (id={d['id']}){score_s}\n\n"
            f"> {d['snippet']}"
        )
    return "\n\n---\n\n".join(lines)


def _format_debug_md(debug):
    if not debug:
        return "_No debug info._"
    parts = [
        f"- retrieve_ms: **{debug.get('retrieve_ms', '?')}**",
        f"- generate_ms: **{debug.get('generate_ms', '?')}**",
        f"- generate_pass: **{debug.get('generate_pass', '?')}**",
        f"- citation_spam_blocked: **{debug.get('citation_spam_blocked', False)}**",
        f"- prompt_tokens_estimate: **{debug.get('prompt_tokens_estimate', '?')}**",
        f"- kept_citations: `{debug.get('kept_citations', [])}`",
        f"- dropped_citations (out-of-range): `{debug.get('dropped_citations', [])}`",
    ]
    raw = debug.get("raw_answer", "")
    if raw:
        parts.append(f"\n**Raw LLM output (pre-hygiene):**\n\n> {raw}")
    return "\n".join(parts)


def main():
    corpus, bm25, faiss_index, embed_model, tokenizer, llm = build_system()

    import gradio as gr

    # Inline SVG spinner: works even when global APP_CSS cannot pierce component shadow DOM.
    _LOADING_HTML = (
        "<div class='rag-loading-banner' role='status' style='display:flex;align-items:center;"
        "gap:0.65rem;padding:0.55rem 0.9rem;border-radius:0.65rem;background:rgba(99,102,241,0.1);"
        "border:1px solid rgba(99,102,241,0.28);font-size:0.95rem;font-weight:600;color:#4338ca;'>"
        "<svg width='20' height='20' viewBox='0 0 50 50' aria-hidden='true' style='flex-shrink:0'>"
        "<circle cx='25' cy='25' r='20' fill='none' stroke='#c7d2fe' stroke-width='6'/>"
        "<circle cx='25' cy='25' r='20' fill='none' stroke='#4338ca' stroke-width='6' "
        "stroke-linecap='round' stroke-dasharray='80 125'>"
        "<animateTransform attributeName='transform' type='rotate' from='0 25 25' to='360 25 25' "
        "dur='0.75s' repeatCount='indefinite'/></circle></svg>"
        "<span>Retrieving documents and generating your answer…</span></div>"
    )
    _IDLE_HTML = (
        "<div class='rag-loading-banner rag-loading--idle' style='display:none' aria-hidden='true'>"
        "</div>"
    )

    def qa_interface(query: str):
        if not query or not query.strip():
            yield (
                _IDLE_HTML,
                "*Enter a question above, then click **Ask** or press Enter.*",
                "_No sources._",
                "_No debug info._",
            )
            return
        yield (
            _LOADING_HTML,
            "_Generating…_",
            "_Retrieving sources…_",
            "_Waiting…_",
        )
        result = answer_question(
            query, bm25, faiss_index, corpus, embed_model, tokenizer, llm, top_k=5
        )
        yield (
            _IDLE_HTML,
            result["answer"],
            _format_sources_md(result["retrieved_docs"]),
            _format_debug_md(result.get("debug", {})),
        )

    blocks_visual, launch_visual = _split_visual_kwargs(gr)
    # Gradio 4: theme/css on Blocks. Gradio 6+: typically on launch() only.
    with gr.Blocks(
        title="Hybrid RAG QA",
        fill_width=False,
        **blocks_visual,
    ) as demo:
        gr.HTML(HERO_HTML)

        with gr.Column(variant="panel", elem_classes=["rag-query-shell"]):
            with gr.Row(equal_height=True, elem_classes=["rag-query-row"]):
                query_box = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. What is overfitting? How does gradient descent work?",
                    lines=2,
                    scale=5,
                    autofocus=True,
                )
                submit = gr.Button("Ask", variant="primary", scale=1, min_width=110)

            gr.Examples(
                examples=[
                    "What is overfitting?",
                    "How does gradient descent work?",
                    "What is reinforcement learning?",
                    "How do I choose features for a classifier?",
                    "What is the difference between bagging and boosting?",
                ],
                inputs=query_box,
                label="Quick examples",
                examples_per_page=6,
            )

        with gr.Column(variant="panel", elem_classes=["rag-output-shell"]):
            loading_host = gr.HTML(
                value=_IDLE_HTML,
                visible=True,
                elem_classes=["rag-loading-host"],
            )
            answer_md = gr.Markdown(
                label="Answer",
                value="_Submit a question to see an answer._",
                elem_classes=["rag-answer-md"],
            )

        with gr.Column(elem_classes=["rag-sources-wrap"]):
            with gr.Accordion("Sources", open=False):
                sources_md = gr.Markdown(value="_No sources yet._")
            with gr.Accordion("Debug", open=False):
                debug_md = gr.Markdown(value="_No debug info yet._")

        _evt = dict(
            fn=qa_interface,
            inputs=[query_box],
            outputs=[loading_host, answer_md, sources_md, debug_md],
        )
        if "show_progress" in inspect.signature(submit.click).parameters:
            submit.click(**_evt, show_progress="full")
        else:
            submit.click(**_evt)
        if "show_progress" in inspect.signature(query_box.submit).parameters:
            query_box.submit(**_evt, show_progress="full")
        else:
            query_box.submit(**_evt)

    demo.queue()
    preferred = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    last_err: Optional[OSError] = None
    for port in range(preferred, preferred + 32):
        try:
            if port != preferred:
                print(f"[app] Port {port - 1} unavailable; trying {port} ...")
            print(f"[app] Open http://127.0.0.1:{port}/ in your browser.")
            launch_kw: dict = {
                "server_name": "0.0.0.0",
                "server_port": port,
                "share": False,
                **launch_visual,
            }
            demo.launch(**launch_kw)
            return
        except OSError as e:
            last_err = e
            err_l = str(e).lower()
            if "port" in err_l or "address" in err_l:
                continue
            raise
    raise RuntimeError(
        f"No free port in {preferred}..{preferred + 31}. "
        "Set GRADIO_SERVER_PORT or free a port. Last error: "
        f"{last_err!r}"
    ) from last_err


if __name__ == "__main__":
    main()
