"""Step 3 — Retrieval-Augmented Generation: find relevant chunks, then ask the LLM to answer
using ONLY those chunks, with numbered citations.

Try it:  python -m src.rag "What documents do I need for an F-1 visa interview?"
         EMBEDDER=hybrid python -m src.rag "..."      (TF-IDF + E5 combined)
"""
import json
import pickle
import re
import sys

import numpy as np

from src import config
from src.embed import get_embedder

SYSTEM_PROMPT = """You are a helpful assistant for students from Azerbaijan who want to study in the USA.
Answer ONLY using the numbered context passages below. Cite the passages you used like [1], [2].
Do not add facts, numbers, dates or conditions that are not written in the passages.
If the context does not contain the answer, say you don't know and suggest checking the official source.
Answer in the same language as the question (English, Russian or Azerbaijani). Be concise."""

NOT_FOUND = {
    "en": "I couldn't find this in the official documents I have. Please check the official source "
          "(e.g. travel.state.gov, studyinthestates.dhs.gov, edu.gov.az) or ask your school's international office.",
    "ru": "Я не нашёл ответа в официальных документах, которые у меня есть. Проверьте официальный источник "
          "(например, travel.state.gov, studyinthestates.dhs.gov, edu.gov.az) или спросите международный офис вашего вуза.",
    "az": "Bu sualın cavabını əlimdə olan rəsmi sənədlərdə tapmadım. Zəhmət olmasa rəsmi mənbəni yoxlayın "
          "(məsələn, travel.state.gov, studyinthestates.dhs.gov, edu.gov.az).",
}


def detect_language(text: str) -> str:
    """Very small heuristic: Cyrillic -> ru, Azerbaijani letters -> az, otherwise en."""
    if any("а" <= ch.lower() <= "я" or ch.lower() == "ё" for ch in text):
        return "ru"
    if any(ch in "əğıöüçşƏĞİÖÜÇŞ" for ch in text):
        return "az"
    return "en"


class Retriever:
    """Dense (E5) or keyword (TF-IDF) search over one index."""

    def __init__(self, name: str = config.EMBEDDER):
        self.name = name
        folder = config.INDEX_DIR / name
        self.vectors = np.load(folder / "vectors.npy")
        with open(folder / "chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        if name == "tfidf":
            with open(folder / "tfidf.pkl", "rb") as f:
                self.embedder = pickle.load(f)
        else:
            self.embedder = get_embedder(name)

    def scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode_query(query)
        return self.vectors @ q                        # cosine similarity (vectors are normalized)

    def search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        s = self.scores(query)
        best = np.argsort(-s)[:k]
        return [{**self.chunks[i], "score": float(s[i])} for i in best]


def reciprocal_rank_fusion(rankings: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Combine several rankings (arrays of chunk indices, best first) into one fused score per chunk.
    RRF: score(chunk) = sum over rankings of 1 / (k + rank). It needs no score normalization,
    which matters because TF-IDF and E5 cosine scores live on very different scales."""
    n = len(rankings[0])
    fused = np.zeros(n)
    for ranking in rankings:
        fused[ranking] += 1.0 / (k + np.arange(1, n + 1))
    return fused


class HybridRetriever:
    """Hybrid search: TF-IDF (exact words, names, form numbers like I-20) + E5 (meaning, other languages),
    combined with Reciprocal Rank Fusion. Both indexes are built from the same chunks, in the same order."""

    name = "hybrid"

    def __init__(self):
        self.keyword = Retriever("tfidf")
        self.dense = Retriever("e5")
        self.chunks = self.dense.chunks
        assert len(self.keyword.chunks) == len(self.chunks), "rebuild both indexes from the same chunks"

    def search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        dense = self.dense.scores(query)
        keyword = self.keyword.scores(query)
        fused = reciprocal_rank_fusion([np.argsort(-dense), np.argsort(-keyword)], k=config.RRF_K)
        best = np.argsort(-fused)[:k]
        # "score" stays the E5 cosine similarity, so the low-confidence check works the same way
        return [{**self.chunks[i], "score": float(dense[i]), "keyword_score": float(keyword[i]),
                 "rrf": float(fused[i])} for i in best]


def get_retriever(name: str = config.EMBEDDER):
    return HybridRetriever() if name == "hybrid" else Retriever(name)


def build_prompt(question: str, passages: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] ({p['title']})\n{p['text']}" for i, p in enumerate(passages, 1))
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def llm_client():
    from openai import OpenAI
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def generate(question: str, passages: list[dict]) -> str:
    if not config.LLM_API_KEY:
        return "(No LLM_API_KEY set — showing the most relevant passages only.)"
    resp = llm_client().chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0.1,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": build_prompt(question, passages)}],
    )
    text = resp.choices[0].message.content or ""
    # some models write citations as 【2】 or 【2†source】 instead of [2] — normalize them
    return re.sub(r"【(\d+)[^】]*】", r"[\1]", text)


def answer(question: str, retriever=None) -> dict:
    retriever = retriever or get_retriever()
    passages = retriever.search(question)
    top = max((p["score"] for p in passages), default=0.0)
    # Refuse instead of guessing when even the best passage is not similar enough to the question.
    # Only meaningful for E5 scores (TF-IDF scores are on another scale), so it is skipped for tfidf.
    if retriever.name != "tfidf" and top < config.MIN_SCORE:
        return {"answer": NOT_FOUND[detect_language(question)], "passages": passages, "refused": True}
    return {"answer": generate(question, passages), "passages": passages, "refused": False}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the Global UGRAD program?"
    result = answer(q)
    print("\nANSWER:\n", result["answer"], "\n\nSOURCES:")
    for i, p in enumerate(result["passages"], 1):
        print(f" [{i}] {p['score']:.3f}  {p['title']}  {p['url'] or p['source']}")
