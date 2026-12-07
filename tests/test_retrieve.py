"""Tests for top-k retrieval."""

from src import ingest, retrieve
from tests.conftest import FAKE_CORPUS


def _load_corpus():
    ingest.ingest_documents(FAKE_CORPUS, ingest.get_collection())


def test_most_relevant_chunk_comes_first(fake_llm, tmp_store):
    _load_corpus()
    results = retrieve.search("what is the grace period for renewal", top_k=3)
    assert results[0]["id"] == "alpha_policy.pdf::p1::c0"
    assert results[0]["source"] == "alpha_policy.pdf"
    assert results[0]["page"] == 1


def test_scores_are_sorted_descending(fake_llm, tmp_store):
    _load_corpus()
    scores = [c["score"] for c in retrieve.search("pre-existing diseases waiting period", top_k=3)]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0001 for s in scores)


def test_top_k_limits_results(fake_llm, tmp_store):
    _load_corpus()
    assert len(retrieve.search("ambulance", top_k=2)) == 2


def test_empty_store_returns_nothing(fake_llm, tmp_store):
    assert retrieve.search("anything") == []
