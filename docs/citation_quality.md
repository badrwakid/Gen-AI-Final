# Citation Quality - Worked Examples

**Milestone 5 (course):** five to ten evaluation questions plus a short note on
citation quality — this file is that short qualitative supplement; quantitative
eval lives in `notebook.ipynb` **§5** and **§10**.

These examples are **illustrative** (target patterns for “good” vs “bad”
citations). Your live `flan-t5-base` strings may differ; always compare with
`debug.kept_citations` / `debug.dropped_citations` in the Gradio **Debug**
accordion or notebook outputs.

Aligned with `notebook.ipynb` §10 and `src/rag.py::apply_citation_hygiene`.

---

## GOOD example (target pattern)

**Query:** *What is overfitting?*

**Top-5 retrieved (titles):**
1. What is the difference between bias-variance trade-off and overfitting?
2. How to reduce overfitting in a deep neural network?
3. Why is overfitting bad in machine learning?
4. Difference between underfitting and overfitting
5. Regularization techniques for combating overfitting

**Generated answer (post-hygiene):**
> Overfitting happens when a model fits the training data too closely,
> capturing noise rather than the underlying signal [Doc 1]. It is detected
> by a large gap between training and validation error and is mitigated by
> regularization, dropout, early stopping, or more training data
> [Doc 2] [Doc 5]. It matters most for high-capacity models on small or
> noisy datasets, where memorization is easy [Doc 3].

**Why this is good:**
- All five retrieved titles are clearly on-topic.
- The answer is fluent prose, not a keyword outline.
- Citations match the documents that support each claim; all indices are in
  `1..5`. `debug.kept_citations` would list the doc ids used.

---

## BAD example (hygiene fixes the citation, not the prose)

**Query:** *How do I choose features for a classifier?*

**Top-5 retrieved (titles, abridged):**
1. Feature selection for binary classification with very small dataset
2. Filter, wrapper, embedded - which feature selection?
3. How important is feature scaling vs feature selection?
4. Difference between PCA and feature selection
5. What does "high-dimensional" mean in classifier feature spaces?

**Raw LLM output (pre-hygiene):**
> Feature selection methods include filter, wrapper, and embedded methods
> [Doc 2] [Doc 8].

**Generated answer (post-hygiene only):**
> Feature selection methods include filter, wrapper, and embedded methods
> [Doc 2].

**Why the raw output was bad:**
- **`[Doc 8]` is invalid** when only five documents were retrieved. Hygiene
  removes out-of-range tags and records `dropped_citations: [8]`.
- The remaining sentence may still be short or shallow — that is a
  **generator** limitation (`flan-t5-base`), not something citation hygiene
  can fix. Improving quality usually means a larger model, better prompt, or
  more context in the snippets.

---

## What citation hygiene buys us

| Failure mode                 | Without hygiene              | With hygiene                                      |
|-----------------------------|------------------------------|---------------------------------------------------|
| LLM cites `[Doc 8]` when K=5 | Broken / misleading cite    | Tag removed; `debug.dropped_citations` shows `[8]` |
| LLM uses only valid `[Doc n]` | Same as model output        | Unchanged; `debug.kept_citations` lists doc ids   |

Hygiene does **not** rewrite bad prose; it only strips impossible citation
tags so the UI never claims support from a document that was not in the
retrieved set.
