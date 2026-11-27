"""Experiment: how does the chunk size change retrieval quality?

Run:  python -m src.experiment_chunks          (tries 400 / 800 / 1200 characters)
Downloads the documents once, re-chunks them for each size, rebuilds the indexes and evaluates
TF-IDF, E5 and hybrid. Writes eval/chunk_size.md and restores the default chunk size at the end.
"""
from src import config, ingest
from src.embed import build_index
from src.evaluate import evaluate, load_questions
from src.rag import get_retriever

SIZES = [400, 800, 1200]
OUT = config.ROOT / "eval" / "chunk_size.md"


def main():
    docs = ingest.load_documents(verbose=False)
    qs = load_questions()
    lines = ["| Chunk size | Chunks | Retriever | Recall@1 | Recall@5 | MRR |", "|---|---|---|---|---|---|"]
    for size in SIZES:
        overlap = min(config.CHUNK_OVERLAP, size // 4)
        n = ingest.write_chunks(docs, size, overlap, verbose=False)
        build_index("tfidf")
        build_index("e5")
        for name in ["tfidf", "e5", "hybrid"]:
            r = evaluate(get_retriever(name), qs, verbose=False)
            print(size, n, r)
            lines.append(f"| {size} | {n} | {name} | {r['recall@1']:.2f} | {r['recall@5']:.2f} | {r['mrr']:.2f} |")
    OUT.write_text("\n".join(lines) + f"\n\n_{len(qs)} questions, overlap = min(150, size/4)._\n", encoding="utf-8")
    print(f"saved -> {OUT}")
    # restore the default index used by the app
    ingest.write_chunks(docs, config.CHUNK_SIZE, config.CHUNK_OVERLAP, verbose=False)
    build_index("tfidf")
    build_index("e5")


if __name__ == "__main__":
    main()
