"""
embeddings.py

A from-scratch embedding space: TF-IDF followed by SVD (this combination is
classic "Latent Semantic Analysis"). It plays the exact same role a
sentence-transformer or an OpenAI embedding call would play in a production
RAG system — turning text into a dense vector where similar meaning sits
close together — but needs zero external model downloads, so it runs
anywhere.

For a production version of this project, swap this module for a hosted or
HF embedding model. Nothing else in the pipeline changes: everything downstream
only talks to `EmbeddingSpace.transform()`.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class EmbeddingSpace:
    def __init__(self, texts, n_components=128):
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=20000)
        tfidf = self.vectorizer.fit_transform(texts)

        n_comp = min(n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        dense = self.svd.fit_transform(tfidf)

        self.embeddings = self._normalize(dense)

    def transform(self, texts):
        tfidf = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf)
        return self._normalize(dense)

    @staticmethod
    def _normalize(matrix):
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return (matrix / norms).astype("float32")
