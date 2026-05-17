# Hybrid RAG QA System

**Team size:** 3 · **Target hardware:** Google Colab free GPU (T4 / V100 when available)

A production-quality Hybrid Retrieval-Augmented Generation Question Answering
system built over a Stack Exchange corpus of top AI and Data Science questions.

**Rubric traceability:** [docs/RUBRIC_ALIGNMENT.md](docs/RUBRIC_ALIGNMENT.md) maps course milestones 1–6 and the StackLite-6K note to notebook sections and repo files.

It combines:

- **BM25** sparse lexical retrieval (`rank_bm25`)
- **Dense semantic** retrieval with `sentence-transformers/all-MiniLM-L6-v2` + FAISS
- **Reciprocal Rank Fusion (RRF)** to merge both rankers
- **`google/flan-t5-base`** as the grounded answer generator
- **Citation hygiene** (out-of-range `[Doc N]` tags removed from model output)
- **Gradio Blocks** UI (Soft theme) for interactive QA

---

## Rubric Checklist (course milestones 1–6 + extras)

| Course milestone | Status | Where |
|:-----------------|:------:|-------|
| **M1** — BM25 + top-10 demo queries | Done | Notebook **§4**, `src/bm25.py` |
| **M2** — MAP@10, MRR@10 | Done | Notebook **§5**, `scripts/eval_retrieval.py` |
| **M3** — MiniLM semantic + nDCG@10 vs BM25 | Done | Notebook **§6–§8**, `src/semantic.py` |
| **M4** — RAG (HF open model) | Done | Notebook **§9**, `src/rag.py` (`google/flan-t5-base`) |
| **M5** — 5–10 eval Qs + citation quality doc | Done | **10** eval titles in **§5** (`seed=42`); **§10**; `docs/citation_quality.md` |
| **M6** — Gradio / Streamlit UI | Done | **`app.py`** (primary demo); notebook **§11** (Colab `share=True`) |
| Dataset loaded + cleaned (~1,485 docs) | Done | Notebook **§2**, `src/utils.py`, `DATASET.md` |
| RRF hybrid fusion | Done | Notebook **§8**, `src/fusion.py` |
| Overlap@10 (BM25 vs semantic) | Done | Notebook **§8.1** |
| Variant-query eval (honesty) | Done | Notebook **§8.2** |
| Citation hygiene (`[Doc N]` out-of-range) | Done | `src/rag.py::apply_citation_hygiene` |
| End-to-end Colab run | Done | `notebook.ipynb` top-to-bottom on T4/V100 |
| Modular `src/` | Done | `src/{utils,bm25,semantic,fusion,rag}.py` |
| Pinned `requirements.txt` | Done | Colab-friendly pins (see **Notes** for Gradio local vs Colab) |
| Team log | Done | `TEAM_LOG.md` |

---

## Project Structure

```
.
├── notebook.ipynb              # End-to-end Colab notebook (build, evaluate, demo)
├── app.py                      # Standalone Gradio Blocks app (python app.py)
├── requirements.txt            # Pinned dependencies (Colab T4 compatible)
├── README.md
├── DATASET.md                  # Corpus details + how to expand to full StackLite
├── TEAM_LOG.md                 # Dated contribution log
├── DataSet/
│   ├── top_ai_questions.json
│   └── top_datascience_questions.json
├── docs/
│   ├── RUBRIC_ALIGNMENT.md       # Course milestones 1–6 ↔ repo map
│   └── citation_quality.md     # Good / bad citation examples (Milestone 5)
├── scripts/
│   └── eval_retrieval.py       # CLI: MAP/MRR/nDCG over the same eval set
└── src/
    ├── __init__.py
    ├── utils.py                # Data loading + HTML cleaning (fail-fast)
    ├── bm25.py                 # BM25 index + retrieval
    ├── semantic.py             # FAISS dense index + retrieval
    ├── fusion.py               # Reciprocal Rank Fusion (RRF) hybrid
    └── rag.py                  # LLM + citation hygiene
```

---

## Dataset note (honesty vs “StackLite-6K”)

The brief references **StackLite-6K** (Kaggle Stack Overflow–style Q&A). This
repo ships a **smaller, topic-focused subset (~1,485 docs)** from **AI** and
**Data Science** Stack Exchange exports—same kind of data, easier Colab
runtime. See [`DATASET.md`](DATASET.md) and
[`docs/RUBRIC_ALIGNMENT.md`](docs/RUBRIC_ALIGNMENT.md) for the explicit gap and
how to swap in the full StackLite CSV after download.

---

## Setup

### 1. Local installation

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows PowerShell

pip install -r requirements.txt
```

### 2. Dataset

The `DataSet/` directory must contain both JSON files:

- `DataSet/top_ai_questions.json`
- `DataSet/top_datascience_questions.json`

Each item is a Stack Exchange question with fields:
`question_id, title, body, tags, score, view_count, is_answered, answer_count, link`.

---

## Run

### Local Gradio UI

```bash
python app.py
```

Then open http://localhost:7860 in your browser. Override the dataset
directory if needed:

```bash
DATA_DIR=/path/to/DataSet python app.py        # Linux / macOS
$env:DATA_DIR="C:\path\to\DataSet"; python app.py    # Windows PowerShell
```

### Retrieval-only evaluation (no LLM)

```bash
python scripts/eval_retrieval.py --data-dir DataSet --num-queries 10
```

### Google Colab (one-command run)

1. Upload `notebook.ipynb` to Colab.
2. Runtime -> Change runtime type -> **T4 GPU**.
3. Upload `top_ai_questions.json` and `top_datascience_questions.json`
   either directly to the Colab session (left panel -> Files), or to
   Google Drive and mount it.
4. The first code cell after **§2** auto-detects common paths
   (`.`, `DataSet`, `/content`, `/content/DataSet`,
   `/content/drive/MyDrive/DataSet`); set `DATA_DIR` manually if you
   put the files somewhere else.
5. **Run all cells**. The final cell launches the Gradio Blocks UI with
   `share=True` so you get a public link.

---

## Pipeline Diagram

```
                      +-------------------------+
                      |     User Question       |
                      +-----------+-------------+
                                  |
                 +----------------+----------------+
                 |                                 |
                 v                                 v
        +-----------------+              +--------------------+
        |   BM25 (sparse) |              |  MiniLM + FAISS    |
        |   rank_bm25     |              |  (dense semantic)  |
        +--------+--------+              +----------+---------+
                 |                                  |
                 |  top-2k                          |  top-2k
                 v                                  v
        +------------------------------------------------------+
        |         Reciprocal Rank Fusion (RRF, k=60)           |
        |    score(d) = sum_r 1 / (k + rank_r(d))              |
        +-------------------------+----------------------------+
                                  |
                                  v  top-k docs (snippet=600 chars)
                       +--------------------------+
                       |   Prompt assembly        |
                       |   (3-4 sentence schema)  |
                       +-------------+------------+
                                     |
                                     v
                          +----------------------+
                          | flan-t5-base (HF)    |
                          | seq2seq generation   |
                          +----------+-----------+
                                     |
                                     v
                       +-------------------------+
                       | Citation hygiene:       |
                       | strip [Doc N] if N > K  |
                       +------------+------------+
                                    |
                                    v
                       +-------------------------+
                       |  Answer + [Doc N] cites |
                       +-------------------------+
```

---

## Evaluation

We don't have human-labeled relevance judgments, so we build
**pseudo-relevance judgments** from the data itself: each question's
title is used as a query, and that question's own `question_id` is
treated as the single relevant document.

- **MAP@10** - average precision over the top-10 ranks; with one relevant
  doc per query, AP simplifies to `1/rank` if found else 0.
- **MRR@10** - mean of `1/rank_of_first_relevant`, 0 if not in top-10.
- **nDCG@10** - log-discounted gain, normalized by the ideal ranking.

The notebook prints a side-by-side table for BM25, semantic, and hybrid.

### Honesty caveats

- Pseudo-qrels (query == indexed title) are a **weak signal**: the query
  literally appears in the document. Expect inflated numbers.
- Notebook §8.2 adds **variant-query evaluation**: same gold `question_id` as
  the first five §5 eval pairs, but the query text is a **body excerpt** (or
  tags + title stub) instead of the exact title — a harder, more realistic
  probe. The table compares MAP / MRR / nDCG for title vs variant.
- See [`docs/citation_quality.md`](docs/citation_quality.md) for one
  good and one bad worked example with analysis.

---

## Team contributions (3 members)

- **Karim ElBatran** — Data & retrieval: corpus loading, HTML cleaning, NLTK,
  BM25 + FAISS indexing.
- **Badr Wakid** — RAG & evaluation: RRF fusion, MAP/MRR/nDCG, §8.2 variant
  eval, `flan-t5-base` prompting, citation hygiene.
- **Hamza Draz** — UI & integration: `app.py` / notebook Gradio, README,
  `DATASET.md`, `docs/citation_quality.md`, Colab path wiring.

See [`TEAM_LOG.md`](TEAM_LOG.md) for dated milestone entries.

---

## Notes

- **`requirements.txt`** pins **Gradio 4.44** for reproducible Colab installs.
  `app.py` is also compatible with **Gradio 6.x** (theme/css on `launch()` when
  supported). Prefer `pip install -r requirements.txt` on Colab before “Run all”.
- `flan-t5-base` (~250M params) is intentionally chosen so the notebook
  runs end-to-end on the free Colab T4 (and on CPU, slower) with **no
  API keys required**. Swap to `flan-t5-large` in `src/rag.py::load_llm`
  for higher quality.
- FAISS is `IndexFlatIP` over L2-normalized embeddings (= exact cosine).
  For larger corpora, switch to `IndexIVFFlat` or `HNSW`.
- The RRF constant `k=60` follows Cormack et al. (2009). Small changes
  rarely matter.
- All retrieval and generation calls are deterministic where possible:
  random seeds set in §1, generation uses beam search (`num_beams=4`).
- Snippets passed to the LLM are 600 chars (was 200) to give the
  generator more grounded context without paying the cost of chunking.
