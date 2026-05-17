# Team Log

## Team (3)

- **Karim ElBatran** — Data & retrieval (corpus loading, BM25 + FAISS indexing)
- **Badr Wakid** — RAG & evaluation (LLM prompting, citation hygiene, MAP/MRR/nDCG, §8.2 variant eval)
- **Hamza Draz** — UI, docs & integration (`app.py`, notebook §11 Gradio, README, dataset docs)

## Log

### 2026-04-20 - Project kickoff (Karim ElBatran)
- Picked Stack Exchange AI + Data Science top-questions JSON dumps as the
  corpus. Wrote `src/utils.py` with HTML cleaning + dedup on `question_id`.
- Decided to ship the focused ~1,485-doc subset rather than the full
  StackLite-6K (see `DATASET.md` for rationale).

### 2026-04-23 - BM25 + FAISS baseline (Karim ElBatran)
- `src/bm25.py` with `rank_bm25.BM25Okapi`, NLTK tokenization.
- `src/semantic.py` with `sentence-transformers/all-MiniLM-L6-v2` +
  `faiss.IndexFlatIP` over L2-normalized embeddings (= exact cosine).
- Both indices build in seconds on Colab T4.

### 2026-04-26 - RRF fusion + retrieval metrics (Badr Wakid)
- `src/fusion.py` implements Reciprocal Rank Fusion (Cormack et al., 2009),
  k=60. Pulls 2*top_k from each retriever before fusing.
- Notebook §5/§7/§8 compute MAP@10, MRR@10, nDCG@10 over pseudo-qrels
  (query=title, relevant=same `question_id`).

### 2026-04-29 - flan-t5-base RAG pipeline (Badr Wakid)
- `src/rag.py` loads `google/flan-t5-base`, builds a structured prompt,
  generates with beam search (num_beams=4), returns `[Doc N]`-style
  citations alongside the answer.
- Initial smoke test: short answers and the occasional out-of-range
  citation (e.g. `[Doc 7]` when only 5 docs were retrieved).

### 2026-05-01 - Gradio v1 (Hamza Draz)
- First-pass `app.py` using `gr.Interface` with three plain textboxes.
- Notebook UI cell mirrored.
- README initial draft with pipeline diagram.

### 2026-05-03 — Rubric alignment pass (all)
- Added [`docs/RUBRIC_ALIGNMENT.md`](docs/RUBRIC_ALIGNMENT.md): maps course
  milestones **1–6**, StackLite-6K note, hardware (Colab T4/V100), and
  deliverables to notebook sections (`§4`–`§11`) and `src/` / `scripts/`.
- README rubric table rewritten to **M1–M6** columns; team names synced with
  this log; Gradio pin vs Colab note clarified.
- Confirmed **§5** uses **10** evaluation queries (`eval_indices`, `seed=42`)
  for Milestone 5 (within the 5–10 requirement).

### 2026-05-04 - Submission polish (all)
- **Snippets** bumped 200 -> 600 chars in BM25/Semantic/Hybrid (notebook +
  `src/`); previously the LLM was being starved of context.
- **Prompt** rewritten to a 3-4 sentence structured template (define /
  mechanism / when-it-matters).
- **Citation hygiene** added: regex-extract `[Doc N]`, drop N > K. (An earlier
  prototype used an extractive fallback; that was removed so the UI always
  shows the LLM output after hygiene.)
- **Overlap@10** Jaccard metric + bar chart added in notebook §8.1
  (sanity-checks that BM25 and Semantic disagree enough to make fusion
  worthwhile).
- **Variant-query evaluation** added in notebook §8.2: reuses the first five
  §5 eval `question_id`s but replaces the title query with a **body excerpt**
  (same gold doc), side-by-side metrics vs title-as-query, plus an honesty
  note that pseudo-qrels are a weak signal.
- **Gradio** `gr.Blocks` UI: standalone `app.py` (full demo layout); notebook
  **§11** Colab cell with `share=True` for public demo link.
- **`scripts/eval_retrieval.py`** added as a single-file CLI reproducing
  the notebook's retrieval metrics from `src/`.
- **`requirements.txt`** pinned to versions known to work on Colab T4.
- **Fail-fast** on empty corpus / missing files in both `src/utils.py`
  and the notebook data-loading cell.
- **Docs**: `DATASET.md` (corpus honesty + how to expand), this
  `TEAM_LOG.md`, `docs/citation_quality.md` (1 good + 1 bad worked
  example), README rubric checklist table.
