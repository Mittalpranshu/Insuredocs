"""Command-line entry point.

Usage:
    python -m src.cli "What is the grace period for renewal?"
    python -m src.cli -v "..."   # also print the step-by-step logs
"""

import argparse
import logging
import re

from google.genai import errors

from src import graph, llm


def print_result(state: dict) -> None:
    print(f"\nStatus:     {state['status']}")
    print(f"Confidence: {state.get('confidence', 0.0):.2f}")

    print("\nAnswer:")
    if state.get("answer"):
        print(f"  {state['answer']}")
    else:
        print("  (no answer given; see the evidence below)")

    if state.get("citations"):
        print("\nCitations:")
        for c in state["citations"]:
            print(f"  - {c['source']}, page {c['page']}  [{c['chunk_id']}]")

    if state["status"] == "needs_human_review":
        print("\nEvidence for the human reviewer:")
        for c in state.get("chunks", []):
            print(f"  - {c['source']}, page {c['page']} (score {c['score']:.3f}): {c['text'][:150]}...")

    # Every trace line starts with "[node_name]", which gives the path taken.
    path = [re.match(r"\[(\w+)\]", line).group(1) for line in state["trace"]]
    print("\nPath:  " + " -> ".join(path))
    print("Trace:")
    for line in state["trace"]:
        print(f"  {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question about the insurance PDFs.")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("-v", "--verbose", action="store_true", help="show log output")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    for name in ("httpx", "httpx2"):  # hide one log line per HTTP request
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        state = graph.run(args.question)
    except llm.MissingAPIKeyError as exc:
        raise SystemExit(f"Error: {exc}")
    except errors.APIError as exc:
        raise SystemExit(f"Gemini API error {exc.code}: {exc.message}\n"
                         "If the model is overloaded, try again later or set GEN_MODEL in .env.")
    print_result(state)


if __name__ == "__main__":
    main()
