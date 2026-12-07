"""Tests for the Streamlit frontend, run headless with a fake graph."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import graph

APP = str(Path(__file__).resolve().parent.parent / "app.py")
CHUNK = {"id": "a::p1::c0", "text": "Grace period is 30 days.", "source": "alpha.pdf", "page": 1, "score": 0.9}


def ask(monkeypatch, **state):
    result = {"chunks": [CHUNK], "citations": [], "answer": None, "trace": ["[retrieve] x"], **state}
    monkeypatch.setattr(graph, "run", lambda question: result)
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].input("a question")
    app.button[0].click().run()
    assert not app.exception
    return app


def test_answer_is_shown_with_its_source(monkeypatch):
    app = ask(monkeypatch, status="answered", answer="30 days",
              citations=[{"chunk_id": "a::p1::c0", "source": "alpha.pdf", "page": 1}])
    assert app.success[0].value == "30 days"
    assert app.expander[0].label == "alpha.pdf, page 1"


def test_human_review_shows_evidence_and_no_answer(monkeypatch):
    app = ask(monkeypatch, status="needs_human_review")
    assert app.warning and not app.success
    assert app.expander[0].label.startswith("alpha.pdf, page 1")


def test_refusal_is_shown(monkeypatch):
    app = ask(monkeypatch, status="refused_no_evidence", answer="Not covered.")
    assert app.info[0].value == "Not covered."
    assert not app.success
