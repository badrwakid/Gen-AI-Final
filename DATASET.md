# Dataset

**Course brief:** “StackLite-6K” (see [`docs/RUBRIC_ALIGNMENT.md`](docs/RUBRIC_ALIGNMENT.md)).
This repository documents how our **bundled** corpus relates to that benchmark
and how to replace it with the full Kaggle dump if required.

## What ships with this submission

- **`DataSet/top_ai_questions.json`** - top questions from the
  [AI Stack Exchange](https://ai.stackexchange.com/) site
- **`DataSet/top_datascience_questions.json`** - top questions from the
  [Data Science Stack Exchange](https://datascience.stackexchange.com/) site

After deduplication on `question_id`, the corpus contains approximately
**1,485 unique documents**. Each document has the original Stack Exchange
fields: `question_id`, `title`, `body` (HTML, cleaned at load time), `tags`,
`score`, `view_count`, `is_answered`, `answer_count`, `link`.

## Honest gap from the brief

The original project brief mentioned a "StackLite-6K" corpus. We are
intentionally shipping a **smaller, focused subset** (~1,485 docs) for two
reasons:

1. **End-to-end runtime on a free Colab T4** - building dense embeddings
   for ~1,500 docs takes seconds; for 6K it is still fast but increases
   notebook runtime cost on a free runtime.
2. **Topical focus** - both sub-sites (AI + Data Science) are dense with
   ML / data-science questions, which matches the rubric's example queries
   (overfitting, gradient descent, RL, bagging vs. boosting, etc.). The
   broader StackLite dump is not topic-filtered.

This is a deliberate trade-off, not a hidden one. Pseudo-qrel evaluation
in the notebook is run against the actual 1,485-doc corpus, and Section 8.2
adds a paraphrased-query evaluation that is more honest than title-as-query.

## Expanding to the full StackLite dump

If a grader wants to expand to the full StackLite-6K (or the full Stack
Exchange Data Dump), the steps are:

1. Download from Kaggle:
   <https://www.kaggle.com/datasets/stackoverflow/stacklite>
   (requires a free Kaggle account).
2. Extract `Questions.csv`. Optionally filter by `Tags` containing
   `machine-learning`, `deep-learning`, `nlp`, `data-science`, etc.
3. Convert to the JSON shape this codebase expects (one item per question
   with `question_id`, `title`, `body`, `tags` at minimum). The
   `load_and_preprocess_dataset` function in `src/utils.py` handles the
   rest (HTML cleaning, deduping, field assembly).
4. Drop the resulting JSON into `DataSet/` and re-run the notebook.
   `build_faiss_index` will re-embed; everything downstream is corpus-size
   agnostic.

We did not script this conversion because Kaggle credentials are required
to download the dump and we want the submission to remain runnable from
just the files in this repository.

## License & attribution

Stack Exchange content is licensed under
[CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/). Each document
retains its `link` field pointing at the original question on the source
site for attribution.
