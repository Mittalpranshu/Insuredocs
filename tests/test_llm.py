"""Tests for the retry helper in the Gemini wrapper (no network)."""

import pytest
from google.genai import errors

from src import llm


def quota_error(delay="50s"):
    return errors.ClientError(429, {"error": {"code": 429, "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}})


def test_reads_server_suggested_delay():
    assert llm._server_retry_delay(quota_error("50s")) == 50.0


def test_retry_waits_as_long_as_server_asks(monkeypatch):
    waits = []
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    replies = [quota_error("7s"), "ok"]

    def call():
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert llm._with_retry(call) == "ok"
    assert waits == [8.0]  # suggested delay plus one second


def test_non_retryable_error_is_raised_immediately(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("should not sleep"))
    bad_request = errors.ClientError(400, {"error": {"code": 400, "message": "bad"}})

    def call():
        raise bad_request

    with pytest.raises(errors.ClientError):
        llm._with_retry(call)
