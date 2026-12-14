"""Pluggable text embedders. TF-IDF works offline; sentence-transformers is used when available."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.data_loader import normalise_query


class TfidfEmbedder:
    name = "tfidf"
    # Minimum cosine similarity for a source to count as "grounding" a response (backend-specific scale).
    grounding = {"qa": 0.30, "ticket": 0.30, "policy": 0.08}

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                          max_features=6000, preprocessor=normalise_query)

    def fit(self, texts):
        self.vectorizer.fit(texts)
        return self

    def encode(self, texts) -> np.ndarray:
        vecs = self.vectorizer.transform(list(texts)).toarray().astype("float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)


class SbertEmbedder:
    name = "sbert"
    grounding = {"qa": 0.55, "ticket": 0.55, "policy": 0.35}

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.SBERT_MODEL)

    def fit(self, texts):
        return self

    def encode(self, texts) -> np.ndarray:
        return self.model.encode(list(texts), normalize_embeddings=True).astype("float32")


def make_embedder(corpus, backend: str = config.EMBEDDING_BACKEND):
    """Pick the backend: 'sbert' if requested/available (auto), otherwise TF-IDF."""
    if backend in ("auto", "sbert"):
        try:
            return SbertEmbedder()
        except Exception:  # package missing or model download blocked
            if backend == "sbert":
                raise
    return TfidfEmbedder().fit(corpus)
