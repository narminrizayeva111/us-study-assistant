"""Step 2 — Embeddings + index: turn every chunk into a vector and save the index.

Run:  python -m src.embed            (uses EMBEDDER from config, default "e5")
      EMBEDDER=tfidf python -m src.embed   (keyword baseline, no model download)
"""
import json
import pickle

import numpy as np

from src import config


def load_chunks() -> list[dict]:
    with open(config.CHUNKS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class E5Embedder:
    """Multilingual neural embeddings. E5 models expect 'query:' / 'passage:' prefixes."""

    name = "e5"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.E5_MODEL)

    def fit(self, texts):  # nothing to train
        return self

    def encode_passages(self, texts):
        return self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True,
                                 show_progress_bar=True)

    def encode_query(self, text):
        return self.model.encode([f"query: {text}"], normalize_embeddings=True)[0]


class TfidfEmbedder:
    """Keyword baseline (TF-IDF). Useful to compare against E5 in the evaluation."""

    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def _norm(self, m):
        m = m.toarray()
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    def encode_passages(self, texts):
        return self._norm(self.vec.transform(texts))

    def encode_query(self, text):
        return self._norm(self.vec.transform([text]))[0]


def get_embedder(name: str):
    return E5Embedder() if name == "e5" else TfidfEmbedder()


def index_exists(name: str = config.EMBEDDER) -> bool:
    parts = ["tfidf", "e5"] if name == "hybrid" else [name]
    return all((config.INDEX_DIR / p / "vectors.npy").exists() for p in parts)


def build_index(name: str = config.EMBEDDER) -> None:
    if name == "hybrid":  # hybrid search = both indexes over the same chunks
        build_index("tfidf")
        build_index("e5")
        return
    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    embedder = get_embedder(name).fit(texts)
    vectors = np.asarray(embedder.encode_passages(texts), dtype=np.float32)

    out = config.INDEX_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", vectors)
    with open(out / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)
    if name == "tfidf":  # the vectorizer must be saved to encode future queries
        with open(out / "tfidf.pkl", "wb") as f:
            pickle.dump(embedder, f)
    print(f"Index '{name}': {vectors.shape[0]} chunks x {vectors.shape[1]} dims -> {out}")


if __name__ == "__main__":
    build_index()
