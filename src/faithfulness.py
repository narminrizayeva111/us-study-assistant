"""Answer-quality check: are the bot's answers supported by the passages it cites? (faithfulness)

Run:  python -m src.faithfulness            (all questions in eval/questions.csv)
      python -m src.faithfulness 10         (first 10 only, to save API calls)
For every question the bot answers, then a second LLM call acts as a strict judge and labels the answer:
  supported   — every claim is backed by the passages
  partial     — mostly backed, but something is added or slightly wrong
  unsupported — the answer contradicts or goes beyond the passages
  no_answer   — the bot said it doesn't know / refused
Writes eval/faithfulness.csv (every answer + verdict + reason) and eval/faithfulness.md (summary).
Note: an LLM judge is itself imperfect — read the 'partial' and 'unsupported' rows yourself.
"""
import csv
import json
import re
import sys
import time

from src import config
from src.evaluate import load_questions
from src.rag import answer, build_prompt, get_retriever, llm_client

OUT_CSV = config.ROOT / "eval" / "faithfulness.csv"
OUT_MD = config.ROOT / "eval" / "faithfulness.md"
LABELS = ["supported", "partial", "unsupported", "no_answer"]

JUDGE_PROMPT = """You are a strict fact-checker. Compare the ANSWER with the numbered PASSAGES.
Label the answer:
- "supported": every factual claim in the answer is stated in the passages
- "partial": mostly stated in the passages, but at least one detail is added, changed or overstated
- "unsupported": the main claim is not in the passages or contradicts them
- "no_answer": the answer says it doesn't know or cannot find the information
Reply with JSON only: {"verdict": "...", "reason": "one short sentence"}"""


def call_with_retry(fn, tries: int = 8):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as err:  # rate limit (429) or temporary network error
            wait = min(60, 10 * (attempt + 1))
            print(f"    retry in {wait}s ({type(err).__name__})")
            time.sleep(wait)
    raise RuntimeError("LLM call failed after retries")


def judge(question: str, passages: list[dict], bot_answer: str) -> dict:
    content = build_prompt(question, passages).replace("\nAnswer:", "") + f"\n\nANSWER:\n{bot_answer}"
    resp = call_with_retry(lambda: llm_client().chat.completions.create(
        model=config.LLM_MODEL, temperature=0,
        messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": content}]))
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    verdict = str(data.get("verdict", "")).lower()
    return {"verdict": verdict if verdict in LABELS else "unparsed", "reason": data.get("reason", text[:200])}


def main(limit: int | None = None):
    if not config.LLM_API_KEY:
        sys.exit("Set LLM_API_KEY in .env first.")
    retriever = get_retriever(config.EMBEDDER)
    qs = load_questions()[:limit] if limit else load_questions()
    rows = []
    for i, row in enumerate(qs, 1):
        result = call_with_retry(lambda: answer(row["question"], retriever))
        if result.get("refused"):
            verdict = {"verdict": "no_answer", "reason": "refused: low retrieval score"}
        else:
            verdict = judge(row["question"], result["passages"], result["answer"])
        cited = bool(re.search(r"\[\d+\]|【\d+", result["answer"]))
        rows.append({"question": row["question"], "answer": result["answer"].replace("\n", " "),
                     "cites_sources": cited, **verdict})
        print(f"{i:>2}/{len(qs)} {verdict['verdict']:<11} {row['question'][:70]}")
        time.sleep(2)  # stay under the free-tier rate limit

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "verdict", "cites_sources", "reason", "answer"])
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    counts = {lab: sum(r["verdict"] == lab for r in rows) for lab in LABELS + ["unparsed"]}
    cited = sum(r["cites_sources"] for r in rows)
    lines = [f"**Faithfulness ({config.LLM_MODEL}, retriever: {config.EMBEDDER}, {n} questions, LLM judge)**", "",
             "| Verdict | Count | Share |", "|---|---|---|"]
    lines += [f"| {lab} | {c} | {c / n:.0%} |" for lab, c in counts.items() if c]
    lines += ["", f"Answers that cite at least one source: {cited}/{n} ({cited / n:.0%})."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"saved -> {OUT_CSV} and {OUT_MD}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
