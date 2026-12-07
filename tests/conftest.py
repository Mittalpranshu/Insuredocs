"""Shared test fixtures: a fake LLM and a tiny fake corpus. No network is used."""

import hashlib
import math
import re

import pytest

from src import config, llm

DIM = 64

# A tiny corpus in the same shape that ingest.load_pdf_pages produces.
FAKE_CORPUS = {
    "alpha_policy.pdf": [
        (1, "The grace period for renewal is 30 days after the premium due date."),
        (2, "Ambulance charges are covered up to INR 2,000 per policy period."),
    ],
    "beta_policy.pdf": [
        (1, "Pre-existing diseases are covered after a waiting period of 48 months."),
    ],
}


def fake_embed(texts, kind="document"):
    """Deterministic bag-of-words embedding: each word adds 1 to a hashed slot.

    Texts that share words get a high cosine similarity, which is enough to
    test retrieval ordering without calling Gemini.
    """
    vectors = []
    for text in texts:
        vec = [0.0] * DIM
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


class FakeLLM:
    """Replaces llm.generate / llm.generate_json with scripted replies."""

    def __init__(self):
        self.json_replies = []  # each item is a dict, or an Exception to raise
        self.rewrites = []
        self.json_calls = 0

    def generate_json(self, prompt, schema, temperature=0.0):
        self.json_calls += 1
        reply = self.json_replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def generate(self, prompt, temperature=0.0):
        return self.rewrites.pop(0) if self.rewrites else "rewritten query"


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "embed", fake_embed)
    monkeypatch.setattr(llm, "generate_json", fake.generate_json)
    monkeypatch.setattr(llm, "generate", fake.generate)
    return fake


@pytest.fixture
def tmp_store(monkeypatch, tmp_path):
    """Point the vector store at a fresh temporary folder."""
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    return tmp_path / "chroma"
