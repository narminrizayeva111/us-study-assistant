# 🎓 Study in the USA Assistant (RAG)

**🔗 Live demo: https://us-study-assistant.streamlit.app**

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from students in Azerbaijan about
**studying in the USA**: the F-1 student visa, working on F-1 status (on-campus jobs, CPT, OPT, STEM OPT),
the Fulbright program and the Azerbaijani State Program for study abroad. It **uses only official documents
and shows its sources**.

> Not legal or immigration advice. The assistant always links to the official source so users can verify.

## Why
Information about scholarships and student visas is spread across many government, embassy and university
websites, partly in English and partly in Azerbaijani. Students ask the same questions again and again.
This assistant searches 14 official sources in **English, Russian and Azerbaijani** and answers with citations.

## How it works
```
official pages / PDFs ──► ingest (clean + chunk) ──► TF-IDF index  +  multilingual E5 index
                                                                 │
user question ──► hybrid search (Reciprocal Rank Fusion) ──► top-5 chunks
              ──► similarity too low? → "not found in official sources"
              ──► otherwise LLM answers ONLY from the chunks, with [1][2] citations
```

| Step | File | What it does |
|---|---|---|
| 1. Ingest | `src/ingest.py` | Downloads URLs from `data/sources.txt`, reads files in `data/raw/`, cleans HTML/PDF text, splits into ~800-char chunks |
| 2. Index | `src/embed.py` | Builds a TF-IDF index and an `intfloat/multilingual-e5-small` index over the same chunks |
| 3. RAG | `src/rag.py` | Hybrid search (TF-IDF + E5 fused with Reciprocal Rank Fusion), low-confidence refusal, grounded prompt with citations |
| 4. Demo | `app.py` | Streamlit chat UI with a "Sources" panel; builds the index on first start |
| 5. Retrieval eval | `src/evaluate.py` | Recall@1, Recall@5, MRR for TF-IDF / E5 / hybrid; calibrates the refusal threshold |
| 6. Chunk experiment | `src/experiment_chunks.py` | Re-runs the evaluation with 400 / 800 / 1200-character chunks |
| 7. Answer eval | `src/faithfulness.py` | LLM-as-judge: is every claim in the answer supported by the cited passages? |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest              # collect + chunk documents
python -m src.evaluate            # build indexes, compare TF-IDF vs E5 vs hybrid
cp .env.example .env              # add a free LLM API key (e.g. Groq)
streamlit run app.py              # chat in your browser
python -m src.faithfulness 20     # optional: check answer faithfulness on 20 questions
```
Without an API key the app still works in "retrieval only" mode (shows the most relevant passages).

## Results

### Retrieval: 49 questions (EN / RU / AZ), 14 sources, 255 chunks
| Retriever | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| TF-IDF (keywords) | 0.78 | 0.88 | 0.82 |
| Multilingual E5 (meaning) | 0.80 | 0.96 | 0.86 |
| **Hybrid: TF-IDF + E5 (RRF)** | **0.90** | **0.98** | **0.93** |

Hybrid search puts the correct source first for 9 of 10 questions. TF-IDF catches exact terms (form numbers like
I-20 or DS-160, program names), while E5 handles paraphrases and questions asked in a different language than the
document. Fusing the two *rankings* (not the raw scores, which live on different scales) gets the best of both.

### Chunk size experiment
| Chunk size | Chunks | TF-IDF MRR | E5 MRR | Hybrid MRR | Hybrid Recall@1 |
|---|---|---|---|---|---|
| 400 | 530 | 0.83 | 0.87 | 0.85 | 0.78 |
| **800** | 255 | 0.82 | 0.86 | **0.93** | **0.90** |
| 1200 | 155 | 0.87 | 0.88 | 0.87 | 0.82 |

800 characters is the best size for hybrid search, so it is the default. Small chunks break answers across pieces;
large chunks mix several topics, which hurts precision at rank 1.

### Answer faithfulness: 20 questions, LLM-as-judge
| Verdict | Share |
|---|---|
| Supported by the cited passages | 95% (19/20) |
| Refused ("not found") | 5% (1/20) |
| Partially supported / unsupported | 0% |

19 of 20 answers cite at least one source. The judge is the same open model (`gpt-oss-20b`), so this is an
automatic first check, not a replacement for human review.

### "Not found" threshold
If the best E5 similarity is below `MIN_SCORE = 0.82`, the bot refuses instead of guessing. On the eval set this
refuses 1 of 49 answerable questions and still lets 3 of 12 off-topic questions through. For those, the prompt makes
the LLM answer "I don't know". E5 similarities of answerable and off-topic questions overlap (0.80–0.84), so a single
threshold cannot separate them perfectly. A re-ranker would be the next improvement.

### Findings and debugging
- **Parsing bug found through the metrics.** One page put its whole article inside a `<header>` tag, so it produced
  0 chunks and every question about it failed. Keeping `<header>` blocks inside `<main>` fixed it (93 → 136 chunks).
- **Some government sites block scripts** (HTTP 403) or render with JavaScript. Those pages are saved manually into
  `data/raw/`; the ingest step warns when a document produces 0 chunks.
- **Model deprecation.** The LLM provider retired the first model; the model is a config value (`LLM_MODEL`), so
  switching took one line.
- **Known limitation.** The LLM can blur conditions, e.g. "60 days after the program *or after OPT*". Citations let
  users check the original text.

## Tech stack
Python · scikit-learn (TF-IDF) · sentence-transformers (multilingual E5) · NumPy · BeautifulSoup · pypdf ·
OpenAI-compatible LLM API (Groq, gpt-oss-20b) · Streamlit Community Cloud

## Next steps
- [x] Hybrid search (TF-IDF + E5)
- [x] Answer-quality evaluation (faithfulness)
- [x] Deploy on Streamlit Community Cloud
- [ ] Cross-encoder re-ranker for better refusal decisions
- [ ] More sources (EducationUSA, Global UGRAD) once they can be collected reliably

## Author
Narmin Rizayeva, M.S. Applied Machine Learning, University of Maryland ·
[LinkedIn](https://www.linkedin.com/in/narmin-rizayeva-167933296/)
