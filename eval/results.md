| Retriever | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| tfidf | 0.78 | 0.88 | 0.82 |
| e5 | 0.80 | 0.96 | 0.86 |
| hybrid | 0.90 | 0.98 | 0.93 |

_49 questions._

**Not-found threshold (E5 similarity):** answerable questions min 0.803 / median 0.877; off-topic max 0.844 / median 0.804. With MIN_SCORE=0.82: 1/49 answerable refused, 3/12 off-topic answered. Suggested: 0.836.
