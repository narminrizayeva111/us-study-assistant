"""Step 3 — Retrieval-Augmented Generation: find relevant chunks, then ask the LLM to answer
using ONLY those chunks, with numbered citations.

Try it:  python -m src.rag "What documents do I need for an F-1 visa interview?"
"""
import json
import pickle
import sys

import numpy as np

from src import config
from src.embed import get_embedder

SYSTEM_PROMPT = """You are a helpful assistant for students from Azerbaijan who want to study in the USA.
Answer ONLY using the numbered context passages below. Cite the passages you used like [1], [2].
If the context does not contain the answer, say you don't know and suggest checking the official source.
Answer in the same language as the question (English, Russian or Azerbaijani). Be concise."""


class Retriever:
    def __init__(self, name: str = config.EMBEDDER):
        folder = config.INDEX_DIR / name
        self.vectors = np.load(folder / "vectors.npy")
        with open(folder / "chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        if name == "tfidf":
            with open(folder / "tfidf.pkl", "rb") as f:
                self.embedder = pickle.load(f)
        else:
            self.embedder = get_embedder(name)

    def search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        q = self.embedder.encode_query(query)
        scores = self.vectors @ q                      # cosine similarity (vectors are normalized)
        best = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in best]


def build_prompt(question: str, passages: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] ({p['title']})\n{p['text']}" for i, p in enumerate(passages, 1))
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def generate(question: str, passages: list[dict]) -> str:
    if not config.LLM_API_KEY:
        return "(No LLM_API_KEY set — showing the most relevant passages only.)"
    from openai import OpenAI
    client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    resp = client.chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0.1,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": build_prompt(question, passages)}],
    )
    return resp.choices[0].message.content


def answer(question: str, retriever: Retriever | None = None) -> dict:
    retriever = retriever or Retriever()
    passages = retriever.search(question)
    return {"answer": generate(question, passages), "passages": passages}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the Global UGRAD program?"
    result = answer(q)
    print("\nANSWER:\n", result["answer"], "\n\nSOURCES:")
    for i, p in enumerate(result["passages"], 1):
        print(f" [{i}] {p['score']:.3f}  {p['title']}  {p['url'] or p['source']}")
