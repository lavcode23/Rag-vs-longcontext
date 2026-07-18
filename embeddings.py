"""
prepare_data.py

Builds our test corpus and evaluation question set from the SQuAD 2.0 dev set.

Why SQuAD: every paragraph is already a clean, real-world "document," and every
answerable question already has a verified ground-truth answer string sitting
inside one specific paragraph. That means we get automatic, objective scoring
(exact match / F1) without needing an LLM to grade another LLM.

We pick 5 unrelated Wikipedia topics so the corpus behaves like a real
multi-document knowledge base, not one continuous article.
"""

import json
import random
import re

random.seed(42)

SOURCE = "data/squad_dev.json"
TITLES = ["Steam_engine", "Oxygen", "Amazon_rainforest", "Ctenophora", "1973_oil_crisis"]


def load_articles():
    with open(SOURCE) as f:
        data = json.load(f)["data"]
    by_title = {a["title"]: a for a in data}
    return {t: by_title[t] for t in TITLES}


def build_corpus(articles):
    """Each paragraph becomes one 'document' with an id and source article."""
    corpus = []
    for title, art in articles.items():
        for i, para in enumerate(art["paragraphs"]):
            corpus.append({
                "doc_id": f"{title}::{i}",
                "article": title,
                "text": para["context"],
            })
    return corpus


def build_single_fact_questions(articles, n_per_article=6):
    """Real SQuAD questions — answer lives in exactly one paragraph."""
    questions = []
    for title, art in articles.items():
        answerable = []
        for i, para in enumerate(art["paragraphs"]):
            for qa in para["qas"]:
                if not qa.get("is_impossible", False) and qa["answers"]:
                    answerable.append({
                        "question": qa["question"],
                        "answer": qa["answers"][0]["text"],
                        "gold_doc_id": f"{title}::{i}",
                        "article": title,
                        "category": "single_fact",
                    })
        questions.extend(random.sample(answerable, min(n_per_article, len(answerable))))
    return questions


def build_needle_in_haystack(articles, n=5):
    """Same as single-fact, but we deliberately pull from the LAST paragraphs
    of each article — the part most likely to get lost if a long-context
    model skims rather than reads carefully."""
    questions = []
    for title, art in articles.items():
        paras = art["paragraphs"]
        tail = paras[-5:]
        offset = len(paras) - len(tail)
        for j, para in enumerate(tail):
            for qa in para["qas"]:
                if not qa.get("is_impossible", False) and qa["answers"]:
                    questions.append({
                        "question": qa["question"],
                        "answer": qa["answers"][0]["text"],
                        "gold_doc_id": f"{title}::{offset + j}",
                        "article": title,
                        "category": "needle_in_haystack",
                    })
                    break
            if len(questions) >= n:
                break
    return questions[:n]


# Hand-written: no single paragraph contains the answer — the model has to
# combine facts from two different articles. RAG's top-k retrieval has to
# retrieve from BOTH source documents to even have a chance; long-context
# sees everything by default.
CROSS_DOCUMENT_QUESTIONS = [
    {
        "question": "Which of our topics involves a fuel-driven process that produces gas as a byproduct: the steam engine or oxygen production?",
        "answer": "steam engine",
        "gold_doc_id": ["Steam_engine::0", "Oxygen::0"],
        "article": "Steam_engine + Oxygen",
        "category": "cross_document",
    },
    {
        "question": "Both the Amazon rainforest and the 1973 oil crisis involve a resource under pressure — name the resource in each case.",
        "answer": "rainforest land/deforestation and oil",
        "gold_doc_id": ["Amazon_rainforest::0", "1973_oil_crisis::0"],
        "article": "Amazon_rainforest + 1973_oil_crisis",
        "category": "cross_document",
    },
    {
        "question": "Which two of our five topics are about a biological organism rather than a technology or historical event?",
        "answer": "Ctenophora and Amazon rainforest",
        "gold_doc_id": ["Ctenophora::0", "Amazon_rainforest::0"],
        "article": "Ctenophora + Amazon_rainforest",
        "category": "cross_document",
    },
]


def main():
    articles = load_articles()
    corpus = build_corpus(articles)

    single_fact = build_single_fact_questions(articles, n_per_article=6)
    needle = build_needle_in_haystack(articles, n=5)
    cross_doc = CROSS_DOCUMENT_QUESTIONS

    all_questions = single_fact + needle + cross_doc
    random.shuffle(all_questions)

    with open("data/corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)

    with open("data/eval_questions.json", "w") as f:
        json.dump(all_questions, f, indent=2)

    total_words = sum(len(d["text"].split()) for d in corpus)
    print(f"Corpus: {len(corpus)} documents across {len(TITLES)} articles, ~{total_words} words (~{int(total_words*1.3)} tokens)")
    print(f"Questions: {len(single_fact)} single-fact, {len(needle)} needle-in-haystack, {len(cross_doc)} cross-document")
    print(f"Total eval questions: {len(all_questions)}")


if __name__ == "__main__":
    main()
