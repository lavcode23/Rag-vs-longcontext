"""
answerer.py

A deliberately simple, transparent "answer model": given a question and a
pool of candidate sentences, score every sentence by word overlap with the
question and return the best match.

This is not how you'd answer in production — a real system swaps this for an
LLM call (see long_context_pipeline.py's `llm_answer` stub for exactly where
that plug-in point is). Using a transparent scorer here means every result in
this benchmark is fully explainable: you can always see *why* an answer was
picked, which matters when you're diagnosing whether a failure came from
retrieval or from generation.
"""

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z0-9']+")


def split_sentences(text):
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _tokens(text):
    return {w.lower() for w in _WORD.findall(text) if w.lower() not in ENGLISH_STOP_WORDS}


def best_matching_sentence(question, candidate_texts):
    """candidate_texts: list of passages to pull sentences from."""
    q_tokens = _tokens(question)
    best = {"sentence": "", "score": 0.0, "source_index": -1}

    for src_idx, text in enumerate(candidate_texts):
        for sent in split_sentences(text):
            s_tokens = _tokens(sent)
            if not s_tokens:
                continue
            overlap = len(q_tokens & s_tokens)
            score = overlap / (len(q_tokens) + 1e-6)
            if score > best["score"]:
                best = {"sentence": sent, "score": score, "source_index": src_idx}

    return best
