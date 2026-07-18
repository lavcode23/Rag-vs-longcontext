"""
long_context_pipeline.py

The "native long context" side of the benchmark. One step, not four:

  1. Feed the ENTIRE corpus, every document, straight in. No embedding step,
     no index, no retrieval. The question is answered by reading everything.

Two modes are provided:

  * LOCAL SIMULATED MODE (runs right now, no API key, no internet):
    uses the same transparent sentence-matching answerer as the RAG
    pipeline, but scans across ALL documents instead of a retrieved subset.
    This is what a long-context model is doing conceptually -- searching a
    huge context for the relevant span -- just without an LLM's actual
    language understanding. It's enough to measure one real thing: how much
    slower and how much noisier answering gets once retrieval stops
    filtering the input.

  * REAL LLM MODE (what you'd actually publish results from): swap in a
    genuine long-context model -- Gemini 1.5 Pro, Claude, or GPT-4.1 -- by
    filling in `llm_answer()` below with your provider's SDK. This sandbox
    can't reach those APIs, so this mode needs to run on your own machine
    with your own key.
"""

import json
import os
import time

from answerer import best_matching_sentence


class LongContextPipeline:
    def __init__(self, corpus_path="data/corpus.json", mode="local_simulated"):
        with open(corpus_path) as f:
            self.corpus = json.load(f)
        self.mode = mode
        self.full_context = "\n\n".join(d["text"] for d in self.corpus)
        self.total_words = len(self.full_context.split())

    def answer(self, question):
        if self.mode == "local_simulated":
            return self._answer_local(question)
        elif self.mode == "llm":
            return self._answer_llm(question)
        raise ValueError(f"Unknown mode: {self.mode}")

    def _answer_local(self, question):
        t0 = time.time()
        result = best_matching_sentence(question, [d["text"] for d in self.corpus])
        elapsed = time.time() - t0

        return {
            "answer": result["sentence"],
            "confidence": result["score"],
            "context_words_seen": self.total_words,
            "total_latency_s": elapsed,
        }

    def _answer_llm(self, question):
        """
        Fill this in with a real long-context model call. Example shapes
        for the three most likely providers -- uncomment and adapt one.
        Set the relevant API key as an environment variable first.
        """
        prompt = (
            "Answer the question using only the context below. "
            "Give a short, direct answer.\n\n"
            f"CONTEXT:\n{self.full_context}\n\nQUESTION: {question}\nANSWER:"
        )

        t0 = time.time()

        # --- Google Gemini (context caching cuts repeat-query cost a lot) ---
        # import google.generativeai as genai
        # genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        # model = genai.GenerativeModel("gemini-1.5-pro")
        # response = model.generate_content(prompt)
        # answer_text = response.text

        # --- Anthropic Claude (use prompt caching on the CONTEXT block) ---
        # import anthropic
        # client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        # response = client.messages.create(
        #     model="claude-sonnet-4-5",
        #     max_tokens=200,
        #     messages=[{"role": "user", "content": prompt}],
        # )
        # answer_text = response.content[0].text

        # --- OpenAI ---
        # from openai import OpenAI
        # client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        # response = client.chat.completions.create(
        #     model="gpt-4.1",
        #     messages=[{"role": "user", "content": prompt}],
        # )
        # answer_text = response.choices[0].message.content

        raise NotImplementedError(
            "Uncomment one provider block above and set the matching API key "
            "env var to run real long-context mode."
        )


if __name__ == "__main__":
    lc = LongContextPipeline(mode="local_simulated")
    demo_q = "What did James Watt improve in 1781?"
    result = lc.answer(demo_q)
    for k, v in result.items():
        print(f"{k}: {v}")
