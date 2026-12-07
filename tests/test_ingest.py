"""Tests for chunking and idempotent ingestion."""

import pytest

from src import ingest, llm
from tests.conftest import FAKE_CORPUS


def test_chunks_respect_size_and_overlap():
    text = "".join(str(i % 10) for i in range(250))
    chunks = ingest.chunk_text(text, size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    # Each chunk starts with the last 20 characters of the previous one.
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur[:20] == prev[-20:]
    # Together the chunks cover the whole text.
    assert chunks[-1].endswith(text[-10:])


def test_short_text_is_one_chunk_and_empty_text_is_none():
    assert ingest.chunk_text("short text", size=100, overlap=20) == ["short text"]
    assert ingest.chunk_text("   \n  ", size=100, overlap=20) == []


def test_whitespace_is_normalised():
    assert ingest.chunk_text("a   b\n\nc", size=100, overlap=10) == ["a b c"]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        ingest.chunk_text("abc", size=10, overlap=10)


def test_ingest_is_idempotent(fake_llm, tmp_store, monkeypatch):
    collection = ingest.get_collection()

    first = ingest.ingest_documents(FAKE_CORPUS, collection)
    assert first == 3
    assert collection.count() == 3

    # The second run must not add or re-embed anything.
    def fail_embed(*args, **kwargs):
        raise AssertionError("embed should not be called for existing chunks")

    monkeypatch.setattr(llm, "embed", fail_embed)
    second = ingest.ingest_documents(FAKE_CORPUS, collection)
    assert second == 0
    assert collection.count() == 3


def test_chunks_store_source_page_and_id(fake_llm, tmp_store):
    collection = ingest.get_collection()
    ingest.ingest_documents(FAKE_CORPUS, collection)
    stored = collection.get(ids=["alpha_policy.pdf::p2::c0"])
    assert stored["metadatas"][0] == {"source": "alpha_policy.pdf", "page": 2, "chunk_id": 0}
    assert "Ambulance" in stored["documents"][0]
