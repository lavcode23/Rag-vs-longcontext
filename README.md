# RAG vs. Long-Context — a from-scratch benchmark

Built solo, from the ground up — no team, no reused code from any prior project.

## What this actually tests

Two ways of getting an LLM to answer questions over a multi-document corpus:

- **RAG**: embed documents → index them → retrieve the top-k most relevant chunks per question → answer using only those chunks.
- **Long-context**: skip retrieval entirely → feed the whole corpus into the model's context window every time → answer using everything.

The corpus is 5 unrelated Wikipedia articles (Steam Engine, Oxygen, Amazon Rainforest, Ctenophora, 1973 Oil Crisis) pulled from the SQuAD 2.0 dataset — 165 paragraphs, ~20,000 words, ~26,000 tokens. Real, messy, multi-topic text, not a toy example.

## Why the results use "recall," not accuracy

This version runs entirely offline with no LLM API calls — everything downloads only from pip and GitHub, no Hugging Face Hub, no OpenAI/Anthropic/Google API. That constraint shaped one real design decision:

Instead of a real language model generating answers, both pipelines share a simple, transparent **word-overlap sentence matcher** (`src/answerer.py`). It's not trying to be a good answerer — it's a stand-in so the *pipeline mechanics* (retrieval, context size, latency, cost) can be measured honestly without hiding behind a black-box model.

Because of that, exact-match/F1 answer-quality scores aren't meaningful here (a plain sentence matcher can't compete with a real LLM at phrasing an answer). What **is** measurable without any LLM in the loop:

- **Context recall** — did the gold answer even appear in what each pipeline handed to the answerer?
- **Latency** — how long retrieval + answering took.
- **Context size / estimated cost** — how many words/tokens each approach processes per query.

## Actual results from this run

| Category | N | RAG recall | RAG latency (ms) | Long-context recall | Long-context latency (ms) |
|---|---|---|---|---|---|
| Single-fact lookup | 30 | 0.93 | 1.1 | 1.00 | 7.9 |
| Needle-in-haystack | 5 | 0.60 | 1.1 | 1.00 | 7.8 |
| Cross-document | 3 | 0.33 | 1.1 | 0.33 | 7.9 |

Average context seen: RAG 349 words vs. long-context 20,103 words.
Illustrative cost/query: RAG $0.00005 vs. long-context $0.094 uncached / $0.011 with context caching (see `COST_PER_1K_TOKENS` in `eval_harness.py` — update before publishing, pricing drifts).

### What this actually shows

- **Long-context's recall advantage is real but structural, not intelligent** — it's 100% by construction on single-fact and needle-in-haystack questions simply because it never filters anything out. RAG's recall drops from 0.93 to 0.60 exactly where you'd expect: information buried in the last few paragraphs of an article is harder for a small retriever to surface.
- **Cross-document recall is 0.33 for both** — because this simple metric checks for an exact answer substring, and cross-document questions need synthesis across sources, not lookup. This is the one place a real LLM is doing real work that this benchmark can't yet measure — it needs the `llm` mode wired up (see below) to become meaningful.
- **The latency and cost gap is the clearest, least ambiguous result** — long-context is ~7x slower and ~180x more expensive per query even on this small 26K-token corpus, before caching. That gap only gets worse with a bigger corpus, and only gets better with aggressive context caching.

## Running it yourself

```bash
pip install -r requirements.txt
python src/prepare_data.py      # builds data/corpus.json and data/eval_questions.json
python src/eval_harness.py      # runs both pipelines, prints the table above, saves results/eval_results.json
```

## Upgrading to a real LLM (do this before publishing final numbers)

Open `src/long_context_pipeline.py`, find `_answer_llm()`, uncomment whichever provider block you want (Gemini, Claude, or OpenAI), set the matching API key as an environment variable, and switch `mode="llm"` when you construct the pipeline. Do the equivalent for the RAG side by swapping the answerer call in `rag_pipeline.py` for a real LLM call over the retrieved context.

Once that's wired up, EM/F1 against the gold answers becomes a fair, real accuracy comparison — and the cross-document category becomes the interesting one to report on, since that's the case long-context is actually supposed to win at.

## Files

```
data/
  squad_dev.json         # raw source (SQuAD 2.0 dev set)
  corpus.json            # 165 paragraphs from 5 articles -- the shared corpus
  eval_questions.json    # 38 questions: single-fact, needle-in-haystack, cross-document
src/
  prepare_data.py        # builds corpus.json + eval_questions.json from SQuAD
  embeddings.py           # TF-IDF + SVD embedding space (swap for a hosted embedding model later)
  answerer.py             # transparent word-overlap sentence matcher (swap for a real LLM later)
  rag_pipeline.py         # embed -> FAISS index -> retrieve top-k -> answer
  long_context_pipeline.py # full corpus every time; local_simulated mode + llm mode stub
  eval_harness.py         # runs both, scores recall/EM/F1/latency/cost, writes results/eval_results.json
results/
  eval_results.json       # per-question results from the last run
```
