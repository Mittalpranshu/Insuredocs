"""Run every question in eval/questions.json through the graph and score it.

Usage:  python -m eval.run_eval            (add --resume to continue a stopped run)

Metrics (all computed from this run, nothing is hardcoded):
- answer accuracy:       answerable questions judged correct by Gemini (strict yes/no).
                         A question the agent did not answer counts as incorrect.
- citation correctness:  answered questions where at least one citation points
                         to the expected source file.
- correct-refusal rate:  unanswerable questions where the agent did NOT give an
                         answer (status refused_no_evidence or needs_human_review).
- status distribution:   how many runs ended in each final status.
"""

import json
import logging
import sys
from collections import Counter
from pathlib import Path

from src import config, graph, llm
from src.ingest import get_collection

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_FILE = EVAL_DIR / "results.json"

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["yes", "no"]}, "reason": {"type": "string"}},
    "required": ["verdict", "reason"],
}

JUDGE_PROMPT = """You are a strict grader. Decide if the CANDIDATE answer is correct compared to the EXPECTED answer.

Rubric:
- "yes" only if the candidate states the same key facts (numbers, limits, durations, conditions) as the expected answer.
- Extra correct detail is fine. Any missing key fact, wrong number or contradiction means "no".
- Wording does not matter, only the facts.

Question: {question}
EXPECTED: {expected}
CANDIDATE: {candidate}
"""


def judge(question: str, expected: str, candidate: str) -> tuple[bool, str]:
    """Gemini as judge, temperature 0. Returns (is_correct, reason)."""
    result = llm.generate_json(
        JUDGE_PROMPT.format(question=question, expected=expected, candidate=candidate),
        JUDGE_SCHEMA,
        temperature=0.0,
    )
    return result["verdict"] == "yes", result["reason"]


def evaluate_one(item: dict) -> dict:
    state = graph.run(item["question"])
    cited_sources = sorted({c["source"] for c in state.get("citations", [])})
    row = {
        "id": item["id"],
        "question": item["question"],
        "answerable": item["answerable"],
        "status": state["status"],
        "answer": state.get("answer"),
        "confidence": state.get("confidence"),
        "cited_sources": cited_sources,
        "trace": state["trace"],
    }
    if item["answerable"]:
        if state["status"] == "answered":
            row["correct"], row["judge_reason"] = judge(item["question"], item["expected_answer"], state["answer"])
            row["citation_correct"] = item["expected_source"] in cited_sources
        else:
            row["correct"], row["judge_reason"] = False, "not answered"
            row["citation_correct"] = None  # nothing was cited, so not scored
    else:
        row["correct_refusal"] = state["status"] in ("refused_no_evidence", "needs_human_review")
    return row


def rate(values: list[bool]) -> str:
    if not values:
        return "n/a"
    return f"{sum(values)}/{len(values)} ({100 * sum(values) / len(values):.0f}%)"


def summarise(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    cited = [r["citation_correct"] for r in answerable if r["citation_correct"] is not None]
    return {
        "answer_accuracy": rate([r["correct"] for r in answerable]),
        "citation_correctness": rate(cited),
        "correct_refusal_rate": rate([r["correct_refusal"] for r in unanswerable]),
        "status_distribution": dict(Counter(r["status"] for r in rows)),
    }


def mark(value) -> str:
    """yes / no for booleans, blank when a metric does not apply to the row."""
    return "" if value is None else ("yes" if value else "no")


def print_markdown(rows: list[dict], summary: dict) -> None:
    print("\n| id | answerable | status | conf | correct | citation ok | refusal ok |")
    print("|----|-----------|--------|------|---------|-------------|------------|")
    for r in rows:
        print(f"| {r['id']} | {mark(r['answerable'])} | {r['status']} | {r['confidence'] or 0:.2f} | "
              f"{mark(r.get('correct'))} | {mark(r.get('citation_correct'))} | {mark(r.get('correct_refusal'))} |")

    print("\n| Metric | Result |")
    print("|--------|--------|")
    print(f"| Answer accuracy (answerable) | {summary['answer_accuracy']} |")
    print(f"| Citation correctness (answered) | {summary['citation_correctness']} |")
    print(f"| Correct-refusal rate (unanswerable) | {summary['correct_refusal_rate']} |")
    statuses = ", ".join(f"{k}: {v}" for k, v in sorted(summary["status_distribution"].items()))
    print(f"| Status distribution | {statuses} |")


def save(rows: list[dict], drafts: list[str]) -> None:
    RESULTS_FILE.write_text(
        json.dumps({"gen_model": config.GEN_MODEL, "embed_model": config.EMBED_MODEL, "summary": summarise(rows),
                    "unverified_questions": drafts, "results": rows}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if not config.GEMINI_API_KEY:
        sys.exit("Error: GEMINI_API_KEY is missing. Copy .env.example to .env and add your key, then re-run.")
    if get_collection().count() == 0:
        sys.exit("Error: the vector store is empty. Run `python -m src.ingest` first.")

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    drafts = [q["id"] for q in questions if q.get("status", "").startswith("DRAFT")]
    if drafts:
        print(f"WARNING: {len(drafts)} questions are still DRAFT (unverified expected answers): {', '.join(drafts)}\n")

    # Results are saved after every question, so a quota error does not lose
    # the run: `--resume` skips the questions that are already done.
    rows = []
    if "--resume" in sys.argv and RESULTS_FILE.exists():
        saved = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        if (saved["gen_model"], saved["embed_model"]) != (config.GEN_MODEL, config.EMBED_MODEL):
            sys.exit("Error: saved results used different models. Run again without --resume.")
        rows = saved["results"]
    done = {r["id"] for r in rows}

    for item in questions:
        if item["id"] in done:
            continue
        print(f"Running {item['id']}: {item['question']}", flush=True)
        rows.append(evaluate_one(item))
        save(rows, drafts)

    print_markdown(rows, summarise(rows))
    print(f"\nSaved detailed results to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
