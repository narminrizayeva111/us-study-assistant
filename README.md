# 🎓 Study in the USA Assistant (RAG)

**🔗 Live demo: https://us-study-assistant.streamlit.app**

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from students in Azerbaijan about
**studying in the USA** — exchange and scholarship programs, the Azerbaijani State Program for study abroad,
and the F-1 student visa — **using only official documents and showing its sources**.

> Not legal or immigration advice. The assistant always links to the official source so users can verify.

## Why
Information about scholarships and student visas is spread across many government and program websites,
partly in English and partly in Azerbaijani. Students ask the same questions again and again.
This assistant searches official sources in **English, Russian and Azerbaijani** and answers with citations.

## How it works
```
official pages / PDFs ──► ingest (clean + chunk) ──► embeddings (multilingual E5) ──► vector index
                                                                                         │
user question ──► embed query ──► top-k similar chunks ──► LLM answers with [1][2] citations
```

| Step | File | What it does |
|---|---|---|
| 1. Ingest | `src/ingest.py` | Downloads URLs from `data/sources.txt`, reads files in `data/raw/`, cleans text, splits into ~800-char chunks |
| 2. Index | `src/embed.py` | Embeds chunks with `intfloat/multilingual-e5-small` (or a TF-IDF baseline) |
| 3. RAG | `src/rag.py` | Cosine-similarity search + prompt that forces grounded, cited answers |
| 4. Demo | `app.py` | Streamlit chat UI with a "Sources" panel |
| 5. Evaluate | `src/evaluate.py` | Recall@1, Recall@5 and MRR of the retriever on `eval/questions.csv` |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest          # 1. collect + chunk documents
python -m src.embed           # 2. build the E5 index
python -m src.evaluate        # 5. compare TF-IDF vs E5 retrieval

cp .env.example .env          # add a free LLM API key (e.g. Groq), then:
export $(cat .env | xargs)
streamlit run app.py          # 4. open the chat in your browser
```
Without an API key the app still works in "retrieval only" mode (shows the most relevant passages).

## Results
| Retriever | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| TF-IDF baseline | 0.81 | 0.93 | 0.87 |
| Multilingual E5 (`multilingual-e5-small`) | **0.85** | **1.00** | **0.89** |

_Evaluation set: 27 questions in English / Russian / Azerbaijani over 5 official sources, 136 chunks (`eval/questions.csv`)._

**Findings**
- E5 finds the right source in the top-5 for every question; TF-IDF misses 2 of 27. One of them is a
  Russian question about an English page, which word matching cannot handle across languages.
- Debugging the metric uncovered a parsing bug: one page put its whole article inside a `<header>` tag,
  so it produced 0 chunks. Keeping `<header>` blocks inside `<main>` raised the index from 93 to 136 chunks.
- The remaining E5 errors are near-misses (rank 3–5) between overlapping sources, such as two official documents
  about the same State Program, or two US government pages about F-1 status.

## Tech stack
Python · sentence-transformers (multilingual E5) · scikit-learn · NumPy · OpenAI-compatible LLM API · Streamlit

## Next steps
- [ ] Hybrid search (TF-IDF + E5) and a re-ranker
- [ ] Answer-quality evaluation (faithfulness to sources)
- [x] Deploy on Streamlit Community Cloud

## Author
Narmin Rizayeva — M.S. Applied Machine Learning, University of Maryland ·
[LinkedIn](https://www.linkedin.com/in/narmin-rizayeva-167933296/)
