# Course Rubric Alignment (Teams of 3)

This document maps the **stated project goal**, **StackLite-6K corpus note**, and **Milestones 1–6** to concrete artifacts in this repository. Use it alongside `README.md` for grading and final submission checks.

---

## Hardware target

- **Primary:** Google Colab **free GPU** (T4; V100 if assigned by Colab).
- **Local:** CPU works (slower LLM); GPU optional.
- **No API keys** required (Hugging Face `google/flan-t5-base` only).

---

## Shared corpus: StackLite-6K

| Rubric expectation | This repo |
|--------------------|-----------|
| StackLite-style Stack Overflow Q&A | **Yes** — same ecosystem: AI + Data Science Stack Exchange JSON dumps, cleaned and deduplicated. |
| Full ~6K-row StackLite CSV from Kaggle | **Not bundled** — ships **~1,485** curated top questions for fast Colab end-to-end runs. |
| Path to full StackLite | **`DATASET.md`** — Kaggle `stackoverflow/stacklite`, conversion notes, optional tag filters. |

This is **documented honestly** in the notebook header, `README.md`, and `DATASET.md` (not a silent substitution).

---

## Milestone → deliverable mapping

| # | Milestone (course) | Required output | Where it is satisfied |
|---|-------------------|-----------------|------------------------|
| **1** | Build BM25 retrieval | Notebook with **top-10** for sample questions | `notebook.ipynb` **§4** (`## 4. BM25 Retrieval`); `src/bm25.py` |
| **2** | Evaluate retrieval | **MAP@10**, **MRR@10** (provided-style protocol) | `notebook.ipynb` **§5**; `scripts/eval_retrieval.py` (same pseudo-qrels) |
| **3** | Add semantic search (MiniLM) | Compare with BM25; **log nDCG@10** | `notebook.ipynb` **§6–§7**; `src/semantic.py`; hybrid table in **§8** |
| **4** | RAG integration | Working RAG with **open-source HF** model | `notebook.ipynb` **§9**; `src/rag.py` (`flan-t5-base` + citation hygiene) |
| **5** | 5–10 eval questions + citation quality | Short doc with **good / bad** examples | **10** pseudo-qrel queries in **§5** (`eval_indices`, `seed=42`); `docs/citation_quality.md` (worked examples + hygiene table) |
| **6** | UI integration | **Gradio** or Streamlit | `app.py` (standalone Gradio Blocks); `notebook.ipynb` **§11** (Colab `share=True` demo) |
| **Finalize** | Submit code, report, video, repo + team log | Code + log in repo; report/video **out of scope for this codebase** | `notebook.ipynb`, `src/`, `scripts/`, `README.md`, `TEAM_LOG.md` |

---

## Project goal checklist (verbatim rubric)

| Requirement | Status |
|-------------|:------:|
| BM25 keyword / lexical search | Yes — `rank_bm25` |
| Semantic embeddings (MiniLM) + dense retrieval | Yes — `all-MiniLM-L6-v2` + FAISS `IndexFlatIP` |
| Fuse both methods (RRF) | Yes — `src/fusion.py` |
| LM generates answers **with citations** from retrieved docs | Yes — `flan-t5-base` + `[Doc k]` + hygiene |
| Interactive UI (Gradio) | Yes — `app.py` + notebook §11 |
| Index provided document set | Yes — `load_and_preprocess_dataset` |
| Retrieve relevant passages | Yes — hybrid top-*k* |
| Clear, factual answers + cited sources | Yes — with honesty caveats in README / §10 |
| Easy live demo | Yes — Gradio |

---

## Evaluation protocol (one sentence)

**Pseudo-qrels:** query = document **title**, single relevant doc = same **`question_id`**; metrics at **k = 10**. See README *Evaluation* for limitations and **§8.2** variant queries.

---

## Team log

Dated contributions: **`TEAM_LOG.md`**.
