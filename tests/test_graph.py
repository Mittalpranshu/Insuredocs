"""Tests for the LangGraph branching and the citation guardrail.

retrieve.search is replaced by a scripted function so each test controls
exactly which chunks (and similarity scores) the graph sees.
"""

import pytest

from src import config, graph, retrieve


def chunk(cid, score, source="alpha_policy.pdf", page=1):
    return {"id": cid, "text": f"text of {cid}", "source": source, "page": page, "score": score}


STRONG = [chunk("a::p1::c0", 0.9), chunk("a::p2::c0", 0.7, page=2)]
WEAK = [chunk("x::p9::c0", 0.2)]


@pytest.fixture
def scripted_search(monkeypatch):
    """Each call to retrieve.search returns the next list in `results`."""
    results = []
    queries = []

    def fake_search(query, top_k=None, chroma_dir=None):
        queries.append(query)
        return results.pop(0)

    monkeypatch.setattr(retrieve, "search", fake_search)
    monkeypatch.setattr(config, "RETRIEVAL_THRESHOLD", 0.5)
    monkeypatch.setattr(config, "CONFIDENCE_THRESHOLD", 0.6)
    monkeypatch.setattr(config, "MAX_REWRITES", 1)
    return results, queries


def good_answer(citations=("a::p1::c0",), confidence=0.9):
    return {"answer": "30 days", "citations": list(citations), "confidence": confidence, "answerable": True}


def path_of(state):
    return [line.split("]")[0].strip("[") for line in state["trace"]]


def test_answered_path(fake_llm, scripted_search):
    results, _ = scripted_search
    results.append(STRONG)
    fake_llm.json_replies.append(good_answer())

    state = graph.run("What is the grace period?")

    assert state["status"] == "answered"
    assert state["answer"] == "30 days"
    assert state["citations"] == [{"chunk_id": "a::p1::c0", "source": "alpha_policy.pdf", "page": 1}]
    assert path_of(state) == ["retrieve", "grade_retrieval", "answer"]


def test_weak_retrieval_triggers_rewrite_then_answers(fake_llm, scripted_search):
    results, queries = scripted_search
    results.extend([WEAK, STRONG])
    fake_llm.rewrites.append("grace period renewal premium")
    fake_llm.json_replies.append(good_answer())

    state = graph.run("how long can I pay late?")

    assert state["status"] == "answered"
    assert state["attempts"] == 1
    assert queries == ["how long can I pay late?", "grace period renewal premium"]
    assert path_of(state) == ["retrieve", "grade_retrieval", "rewrite_query", "retrieve", "grade_retrieval", "answer"]


def test_low_confidence_after_retry_goes_to_human_review(fake_llm, scripted_search):
    results, _ = scripted_search
    results.extend([STRONG, STRONG])
    fake_llm.json_replies.extend([good_answer(confidence=0.3), good_answer(confidence=0.3)])

    state = graph.run("an ambiguous question")

    assert state["status"] == "needs_human_review"
    assert state["answer"] is None  # no fabricated answer
    assert state["chunks"]  # evidence is attached for the reviewer
    assert path_of(state)[-1] == "human_review"
    assert state["attempts"] == 1


def test_unanswerable_question_is_refused(fake_llm, scripted_search):
    results, _ = scripted_search
    results.extend([STRONG, STRONG])
    no_answer = {"answer": "not covered", "citations": [], "confidence": 0.1, "answerable": False}
    fake_llm.json_replies.extend([no_answer, dict(no_answer)])

    state = graph.run("What is the CEO's salary?")

    assert state["status"] == "refused_no_evidence"
    assert state["citations"] == []
    assert "rewrite_query" in path_of(state)  # it tried once before refusing


def test_invalid_citation_is_dropped_and_confidence_lowered(fake_llm, scripted_search):
    fake_llm.json_replies.append(good_answer(citations=["a::p1::c0", "made-up-id"], confidence=0.9))

    # Call the answer node directly to inspect its output before routing.
    update = graph.answer_node({"question": "What is the grace period?", "chunks": STRONG})

    assert [c["chunk_id"] for c in update["citations"]] == ["a::p1::c0"]
    assert update["confidence"] == pytest.approx(0.45)  # 0.9 halved for one bad citation
    assert update["status"] == "low_confidence"  # 0.45 is below the 0.6 threshold
    assert "made-up-id" in update["trace"][0]


def test_verify_citations_directly():
    valid, conf, dropped = graph.verify_citations(["a::p1::c0", "nope", "a::p1::c0"], STRONG, 1.0)
    assert [c["chunk_id"] for c in valid] == ["a::p1::c0"]
    assert dropped == ["nope"]
    assert conf == 0.5


def test_citation_wrapped_in_brackets_is_accepted():
    valid, conf, dropped = graph.verify_citations(["[a::p1::c0]", "a::p1::c0"], STRONG, 1.0)
    assert [c["chunk_id"] for c in valid] == ["a::p1::c0"]
    assert dropped == [] and conf == 1.0


def test_only_invalid_citations_means_zero_confidence(fake_llm, scripted_search):
    results, _ = scripted_search
    results.extend([STRONG, STRONG])
    fake_llm.json_replies.extend([good_answer(citations=["fake"]), good_answer(citations=["fake"])])

    state = graph.run("question")

    assert state["status"] == "needs_human_review"


def test_invalid_json_is_retried_once(fake_llm, scripted_search):
    results, _ = scripted_search
    results.append(STRONG)
    fake_llm.json_replies.extend([ValueError("bad json"), good_answer()])

    state = graph.run("What is the grace period?")

    assert state["status"] == "answered"
    assert fake_llm.json_calls == 2
