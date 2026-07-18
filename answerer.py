"""
eval_harness.py

Runs both pipelines over the same question set and scores them the same way,
so the comparison is fair. Scoring uses SQuAD-style Exact Match / F1 against
the ground-truth answer string -- automatic and objective, no LLM judge needed.

Cost estimates are illustrative only (see COST_PER_1K_TOKENS) -- update the
numbers before you publish, provider pricing changes often.
"""

import json
import re
import string
from collections import Counter

from rag_pipeline import RAGPipeline
from long_context_pipeline import LongContextPipeline

# Rough, illustrative $/1K tokens. UPDATE THESE before publishing real numbers --
# check current provider pricing pages, this will drift.
COST_PER_1K_TOKENS = {
    "rag_context": 0.0001,      # a few hundred words of retrieved context
    "long_context": 0.0035,     # ~26K tokens of full corpus, per query, no caching
    "long_context_cached": 0.0004,  # same corpus, with provider context caching
}


def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return int(normalize_answer(pred) == normalize_answer(gold))


def f1_score(pred, gold):
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return int(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def context_recall(gold_answer, context_text):
    """Did the retrieved/scanned context even CONTAIN the gold answer text?
    This is answerable without any LLM in the loop -- it isolates retrieval
    quality from generation quality, which the toy sentence-answerer can't
    fairly measure on its own (see README)."""
    return int(normalize_answer(gold_answer) in normalize_answer(context_text))


def run_eval():
    with open("data/eval_questions.json") as f:
        questions = json.load(f)

    rag = RAGPipeline()
    lc = LongContextPipeline(mode="local_simulated")

    rows = []
    for q in questions:
        gold = q["answer"]

        rag_retrieved = rag.retrieve(q["question"])
        rag_context_text = " ".join(r["text"] for r in rag_retrieved)
        rag_result = rag.answer(q["question"])

        lc_result = lc.answer(q["question"])
        lc_context_text = lc.full_context  # everything, always

        rows.append({
            "question": q["question"],
            "category": q["category"],
            "gold_answer": gold,
            "rag_answer": rag_result["answer"],
            "rag_context_recall": context_recall(gold, rag_context_text),
            "rag_em": exact_match(rag_result["answer"], gold),
            "rag_f1": round(f1_score(rag_result["answer"], gold), 3),
            "rag_latency_s": round(rag_result["total_latency_s"], 4),
            "rag_context_words": rag_result["context_words_seen"],
            "lc_answer": lc_result["answer"],
            "lc_context_recall": context_recall(gold, lc_context_text),
            "lc_em": exact_match(lc_result["answer"], gold),
            "lc_f1": round(f1_score(lc_result["answer"], gold), 3),
            "lc_latency_s": round(lc_result["total_latency_s"], 4),
            "lc_context_words": lc_result["context_words_seen"],
        })

    return rows


def summarize(rows):
    by_category = {}
    for r in rows:
        cat = r["category"]
        by_category.setdefault(cat, []).append(r)

    print(f"{'Category':<18} {'N':>3}  {'RAG recall':>10} {'RAG ms':>8}  |  {'LC recall':>9} {'LC ms':>8}")
    print("-" * 90)

    for cat, group in by_category.items():
        n = len(group)
        rag_recall = sum(r["rag_context_recall"] for r in group) / n
        rag_ms = sum(r["rag_latency_s"] for r in group) / n * 1000
        lc_recall = sum(r["lc_context_recall"] for r in group) / n
        lc_ms = sum(r["lc_latency_s"] for r in group) / n * 1000
        print(f"{cat:<18} {n:>3}  {rag_recall:>10.2f} {rag_ms:>8.2f}  |  {lc_recall:>9.2f} {lc_ms:>8.2f}")

    n = len(rows)
    rag_words_avg = sum(r["rag_context_words"] for r in rows) / n
    lc_words_avg = sum(r["lc_context_words"] for r in rows) / n
    rag_cost = rag_words_avg / 750 * COST_PER_1K_TOKENS["rag_context"]  # ~750 words/1K tokens
    lc_cost = lc_words_avg / 750 * COST_PER_1K_TOKENS["long_context"]
    lc_cost_cached = lc_words_avg / 750 * COST_PER_1K_TOKENS["long_context_cached"]

    print("-" * 90)
    print(f"Avg context seen -- RAG: {rag_words_avg:.0f} words   Long-context: {lc_words_avg:.0f} words")
    print(f"Illustrative cost/query -- RAG: ${rag_cost:.5f}   Long-context (no cache): ${lc_cost:.5f}   Long-context (cached): ${lc_cost_cached:.5f}")


if __name__ == "__main__":
    rows = run_eval()
    with open("results/eval_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    summarize(rows)
