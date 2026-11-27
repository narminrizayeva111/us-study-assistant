"""Smoke test: runs the whole pipeline on two tiny fake documents with the TF-IDF embedder
(no internet, no API key needed).  Run:  python -m tests.test_pipeline
"""
import os
import tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp())
(tmp / "raw").mkdir()
(tmp / "raw" / "visa_notes.txt").write_text(
    "Fake test document about visas.\n\nTo apply for a student visa you fill in an online form "
    "and attend an interview at the embassy. Bring your passport and school letter.\n\n" * 3)
(tmp / "raw" / "scholarship_notes.md").write_text(
    "Fake test document about scholarships.\n\nA scholarship pays tuition fees. Students send an "
    "application with transcripts and a motivation letter before the deadline.\n\n" * 3)
os.environ["DATA_DIR"] = str(tmp)
os.environ["EMBEDDER"] = "tfidf"

from src import ingest, embed, rag  # noqa: E402  (import after env vars are set)

ingest.main()
embed.build_index("tfidf")
retriever = rag.Retriever("tfidf")
top = retriever.search("what do I bring to the visa interview?", k=1)[0]
assert top["source"] == "visa_notes.txt", top
top = retriever.search("scholarship application transcripts", k=1)[0]
assert top["source"] == "scholarship_notes.md", top
print("ANSWER (no key):", rag.answer("visa interview", retriever)["answer"])

# hybrid search: Reciprocal Rank Fusion rewards chunks ranked high by BOTH retrievers
import numpy as np  # noqa: E402
fused = rag.reciprocal_rank_fusion([np.array([2, 0, 1]), np.array([2, 1, 0])])
assert fused.argmax() == 2, fused
# "not found" message is returned in the language of the question
assert rag.detect_language("Сколько дней?") == "ru"
assert rag.detect_language("Neçə gün qala bilərəm?") == "az"
assert rag.detect_language("How many days?") == "en"
print("All tests passed ✅")
