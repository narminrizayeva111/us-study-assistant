"""Step 5 — Evaluation: how often does the retriever find the right document?

eval/questions.csv has two columns:  question,expected_source
  expected_source = a piece of the file name or URL that contains the correct answer
eval/offtopic.txt  = questions the documents CANNOT answer (used to calibrate the "not found" threshold)

Run:  python -m src.evaluate                 -> TF-IDF vs E5 vs hybrid (Recall@1, Recall@5, MRR)
      python -m src.evaluate --no-build      -> reuse the existing indexes
Results are also saved to eval/results.md.
"""
import csv
import sys

import numpy as np

from src import config
from src.embed import build_index
from src.rag import get_retriever

QUESTIONS_FILE = config.ROOT / "eval" / "questions.csv"
OFFTOPIC_FILE = config.ROOT / "eval" / "offtopic.txt"
RESULTS_FILE = config.ROOT / "eval" / "results.md"
NAMES = ["tfidf", "e5", "hybrid"]


def load_questions():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row["question"].strip()]


def evaluate(retriever, questions, k: int = 5, verbose: bool = True) -> dict:
    hits1 = hitsk = rr = 0.0
    for row in questions:
        results = retriever.search(row["question"], k=k)
        expected = row["expected_source"].strip().lower()
        ranks = [i for i, r in enumerate(results, 1) if expected in (r["source"] + r["url"]).lower()]
        if ranks:
            hits1 += ranks[0] == 1
            hitsk += 1
            rr += 1 / ranks[0]
        if verbose and (not ranks or ranks[0] != 1):
            got = results[0]["source"] if results else "-"
            where = f"rank {ranks[0]}" if ranks else f"not in top-{k}"
            print(f"  [{retriever.name}] {where}: {row['question'][:60]!r} -> top-1 was {got!r}")
    n = len(questions)
    return {"embedder": retriever.name, "n": n, "recall@1": hits1 / n, f"recall@{k}": hitsk / n, "mrr": rr / n}


def calibrate_threshold(dense_retriever, questions) -> dict:
    """Compare the best E5 similarity for answerable questions vs off-topic ones.
    A good MIN_SCORE sits between the two groups."""
    if not OFFTOPIC_FILE.exists():
        return {}
    offtopic = [q.strip() for q in OFFTOPIC_FILE.read_text(encoding="utf-8").splitlines()
                if q.strip() and not q.startswith("#")]
    on = np.array([dense_retriever.search(r["question"], k=1)[0]["score"] for r in questions])
    off = np.array([dense_retriever.search(q, k=1)[0]["score"] for q in offtopic])
    t = config.MIN_SCORE
    return {"answerable_min": on.min(), "answerable_median": float(np.median(on)),
            "offtopic_max": off.max(), "offtopic_median": float(np.median(off)),
            "suggested": round(float((np.percentile(on, 5) + np.percentile(off, 95)) / 2), 3),
            "current": t, "answerable_refused": int((on < t).sum()), "offtopic_answered": int((off >= t).sum()),
            "n_on": len(on), "n_off": len(off)}


def write_results(rows: list[dict], calib: dict) -> None:
    lines = ["| Retriever | Recall@1 | Recall@5 | MRR |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['embedder']} | {r['recall@1']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} |")
    lines.append(f"\n_{rows[0]['n']} questions._")
    if calib:
        lines.append(
            f"\n**Not-found threshold (E5 similarity):** answerable questions min {calib['answerable_min']:.3f} / "
            f"median {calib['answerable_median']:.3f}; off-topic max {calib['offtopic_max']:.3f} / "
            f"median {calib['offtopic_median']:.3f}. With MIN_SCORE={calib['current']}: "
            f"{calib['answerable_refused']}/{calib['n_on']} answerable refused, "
            f"{calib['offtopic_answered']}/{calib['n_off']} off-topic answered. Suggested: {calib['suggested']}.")
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(names=NAMES, build: bool = True) -> list[dict]:
    qs = load_questions()
    if build:
        for part in {"tfidf", "e5"} & set(sum([["tfidf", "e5"] if n == "hybrid" else [n] for n in names], [])):
            build_index(part)
    rows, retrievers = [], {}
    for name in names:
        retrievers[name] = get_retriever(name)
        rows.append(evaluate(retrievers[name], qs))
        print(rows[-1])
    calib = calibrate_threshold(retrievers.get("e5") or get_retriever("e5"), qs) if "e5" in names else {}
    if calib:
        print("threshold:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in calib.items()})
    write_results(rows, calib)
    print(f"saved -> {RESULTS_FILE}")
    return rows


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or NAMES, build="--no-build" not in sys.argv)
