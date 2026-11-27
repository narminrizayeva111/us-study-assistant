"""Step 5 — Evaluation: how often does the retriever find the right document?

eval/questions.csv has two columns:  question,expected_source
  expected_source = a piece of the file name or URL that contains the correct answer
                    (e.g. "travel.state.gov" or "dovlet_proqrami.pdf")

Run:  python -m src.evaluate            -> compares TF-IDF vs E5 (Recall@1, Recall@5, MRR)
This gives you real numbers for your resume, e.g. "E5 retrieval reached 0.90 Recall@5 vs 0.62 for TF-IDF".
"""
import csv
import sys

from src import config
from src.embed import build_index
from src.rag import Retriever

QUESTIONS_FILE = config.ROOT / "eval" / "questions.csv"


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["question"].strip()]


def evaluate(name: str, questions, k: int = 5) -> dict:
    retriever = Retriever(name)
    hits1 = hitsk = rr = 0.0
    for row in questions:
        results = retriever.search(row["question"], k=k)
        expected = row["expected_source"].strip().lower()
        ranks = [i for i, r in enumerate(results, 1) if expected in (r["source"] + r["url"]).lower()]
        if ranks:
            hits1 += ranks[0] == 1
            hitsk += 1
            rr += 1 / ranks[0]
        if not ranks or ranks[0] != 1:
            got = results[0]["source"] if results else "-"
            where = f"rank {ranks[0]}" if ranks else "not in top-5"
            print(f"  [{name}] {where}: {row['question'][:60]!r} -> top-1 was {got!r}")
    n = len(questions)
    return {"embedder": name, "n": n, "recall@1": hits1 / n, f"recall@{k}": hitsk / n, "mrr": rr / n}


if __name__ == "__main__":
    names = sys.argv[1:] or ["tfidf", "e5"]
    qs = load_questions()
    for name in names:
        build_index(name)
        print(evaluate(name, qs))
