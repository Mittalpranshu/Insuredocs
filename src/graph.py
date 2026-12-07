"""The LangGraph workflow that answers a question from the insurance PDFs.

    retrieve -> grade_retrieval -> answer -> END (answered / refused_no_evidence)
                    |                |
                    |  weak          |  low confidence or no evidence
                    v                v
                 rewrite_query <-----+   (at most MAX_REWRITES times)
                    |
                    +--> retrieve (again)

    answer --(still low confidence after the retry)--> human_review -> END

Design rule: the agent prefers refusing or escalating to a human over guessing.
"""

import logging
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph

from src import config, llm, retrieve

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    question: str
    rewritten_question: str  # set by rewrite_query; used for the next retrieval
    chunks: list[dict]  # retrieved chunks: {id, text, source, page, score}
    retrieval_weak: bool  # set by grade_retrieval
    answer: str | None
    citations: list[dict]  # verified citations: {chunk_id, source, page}
    confidence: float
    attempts: int  # how many times the query has been rewritten
    status: str  # final: answered / refused_no_evidence / needs_human_review
    # operator.add tells LangGraph to APPEND each node's trace lines instead of
    # overwriting the list, so the full path through the graph is kept.
    trace: Annotated[list[str], operator.add]


def _log(node: str, message: str) -> list[str]:
    """Log a step and return it as a one-item trace list for the state update."""
    line = f"[{node}] {message}"
    logger.info(line)
    return [line]


# JSON Schema the answer node asks Gemini to follow.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "answerable": {"type": "boolean"},
    },
    "required": ["answer", "citations", "confidence", "answerable"],
}

ANSWER_PROMPT = """You are an insurance policy assistant. Answer the question using ONLY the context chunks below.

Rules:
- Use only facts stated in the chunks. Do not use outside knowledge.
- Cite the chunk ids (exactly as written in square brackets) that support your answer.
- If the chunks do not contain the answer, set answerable to false, citations to [] and say that the documents do not cover it.
- confidence is a number from 0 to 1: how fully the cited chunks support your answer.
- Keep the answer short and factual.

Context:
{context}

Question: {question}
"""

REWRITE_PROMPT = """Rewrite the user's question into a short search query for finding the relevant clause in Indian health insurance policy documents.
Use the formal terms a policy document would use (for example "waiting period", "sum insured", "pre-existing disease").
Keep any insurer or policy name from the question (for example "SBI General", "National Mediclaim", "United India").
Return only the query text.

Question: {question}
"""


# ---------------------------------------------------------------- nodes ----

def retrieve_node(state: AgentState) -> dict:
    query = state.get("rewritten_question") or state["question"]
    chunks = retrieve.search(query)
    best = chunks[0]["score"] if chunks else 0.0
    return {"chunks": chunks, "trace": _log("retrieve", f"query={query!r}, {len(chunks)} chunks, best score={best:.3f}")}


def grade_retrieval_node(state: AgentState) -> dict:
    best = state["chunks"][0]["score"] if state["chunks"] else 0.0
    weak = best < config.RETRIEVAL_THRESHOLD
    verdict = "weak" if weak else "ok"
    return {
        "retrieval_weak": weak,
        "trace": _log("grade_retrieval", f"best score {best:.3f} vs threshold {config.RETRIEVAL_THRESHOLD} -> {verdict}"),
    }


def _ask_for_answer(question: str, chunks: list[dict]) -> dict | None:
    """Call Gemini for a JSON answer. Retry once on invalid JSON, else return None."""
    context = "\n\n".join(f"[{c['id']}] (source: {c['source']}, page {c['page']})\n{c['text']}" for c in chunks)
    prompt = ANSWER_PROMPT.format(context=context, question=question)
    for attempt in (1, 2):
        try:
            data = llm.generate_json(prompt, ANSWER_SCHEMA)
            if isinstance(data, dict) and all(k in data for k in ANSWER_SCHEMA["required"]):
                return data
            logger.warning("Answer JSON missing fields (attempt %d)", attempt)
        except ValueError as exc:
            logger.warning("Answer JSON invalid (attempt %d): %s", attempt, exc)
    return None


def verify_citations(cited_ids: list[str], chunks: list[dict], confidence: float) -> tuple[list[dict], float, list[str]]:
    """Keep only citations that point at a retrieved chunk.

    Returns (valid citations, adjusted confidence, dropped ids). Every dropped
    id halves the confidence, because a made-up citation is a strong signal
    that the answer itself may be made up.
    """
    by_id = {c["id"]: c for c in chunks}
    valid, dropped = [], []
    # The prompt shows ids as [id], so the model sometimes copies the brackets too.
    cleaned = [cid.strip().removeprefix("[").removesuffix("]") for cid in cited_ids]
    for cid in dict.fromkeys(cleaned):  # dict.fromkeys removes duplicates, keeps order
        if cid in by_id:
            valid.append({"chunk_id": cid, "source": by_id[cid]["source"], "page": by_id[cid]["page"]})
        else:
            dropped.append(cid)
    for _ in dropped:
        confidence *= 0.5
    return valid, confidence, dropped


def answer_node(state: AgentState) -> dict:
    data = _ask_for_answer(state["question"], state["chunks"])

    if data is None:
        # Two invalid responses in a row: treat as a low-confidence answer.
        return {"answer": None, "citations": [], "confidence": 0.0, "status": "low_confidence",
                "trace": _log("answer", "invalid JSON twice -> low confidence")}

    if not data["answerable"]:
        return {"answer": "The documents do not contain enough information to answer this question.",
                "citations": [], "confidence": float(data["confidence"]), "status": "refused_no_evidence",
                "trace": _log("answer", "model says the context does not contain the answer")}

    citations, confidence, dropped = verify_citations(data["citations"], state["chunks"], float(data["confidence"]))
    if not citations:
        confidence = 0.0  # an answer with no verifiable source is never trusted
    status = "answered" if confidence >= config.CONFIDENCE_THRESHOLD else "low_confidence"
    note = f", dropped invalid citations {dropped}" if dropped else ""
    return {"answer": data["answer"], "citations": citations, "confidence": round(confidence, 3), "status": status,
            "trace": _log("answer", f"confidence={confidence:.2f}, {len(citations)} citations{note} -> {status}")}


def rewrite_query_node(state: AgentState) -> dict:
    rewritten = llm.generate(REWRITE_PROMPT.format(question=state["question"]))
    attempts = state.get("attempts", 0) + 1
    return {"rewritten_question": rewritten, "attempts": attempts,
            "trace": _log("rewrite_query", f"attempt {attempts}: {rewritten!r}")}


def human_review_node(state: AgentState) -> dict:
    # No fabricated answer: hand the best evidence to a person instead.
    return {"status": "needs_human_review", "answer": None, "citations": [], "chunks": state["chunks"][:3],
            "trace": _log("human_review", "still low confidence after retry -> escalate with top 3 chunks")}


# -------------------------------------------------------------- routing ----

def _can_retry(state: AgentState) -> bool:
    return state.get("attempts", 0) < config.MAX_REWRITES


def route_after_grading(state: AgentState) -> str:
    if state["retrieval_weak"] and _can_retry(state):
        return "rewrite_query"
    # Strong retrieval, or weak but out of retries: let the answer node decide
    # (it will refuse if the chunks do not contain the answer).
    return "answer"


def route_after_answer(state: AgentState) -> str:
    if state["status"] == "answered":
        return END
    if _can_retry(state):
        return "rewrite_query"  # refused or low confidence: try a better query once
    if state["status"] == "refused_no_evidence":
        return END
    return "human_review"  # still low confidence after the retry


# ---------------------------------------------------------------- graph ----

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_retrieval", grade_retrieval_node)
    graph.add_node("answer", answer_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("human_review", human_review_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade_retrieval")
    graph.add_conditional_edges("grade_retrieval", route_after_grading, ["rewrite_query", "answer"])
    graph.add_conditional_edges("answer", route_after_answer, ["rewrite_query", "human_review", END])
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("human_review", END)
    return graph.compile()


def run(question: str) -> AgentState:
    """Run one question through the graph and return the final state."""
    initial: AgentState = {"question": question, "attempts": 0, "trace": [], "citations": [],
                           "answer": None, "confidence": 0.0, "status": "started"}
    return build_graph().invoke(initial)
