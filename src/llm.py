"""Thin wrapper around the Gemini API (official `google-genai` SDK).

Only three functions are exposed: embed(), generate() and generate_json().
The rest of the project never touches the SDK directly, which makes it easy
to swap models and to replace this whole module with a fake in tests.
"""

import json
import logging
import time

from google import genai
from google.genai import errors, types

from src import config

logger = logging.getLogger(__name__)

_client = None  # created lazily so importing this module never needs a key
EMBED_BATCH_SIZE = 50  # texts per embedding request
RETRYABLE_CODES = {429, 500, 503}  # rate limit and transient server errors


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is not configured."""


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client


def _server_retry_delay(exc: errors.APIError) -> float | None:
    """Read the wait time the API suggests on a 429 (RetryInfo, e.g. "50s")."""
    details = (exc.details or {}).get("error", {}).get("details", []) if isinstance(exc.details, dict) else []
    for item in details:
        if item.get("@type", "").endswith("RetryInfo") and "retryDelay" in item:
            return float(item["retryDelay"].rstrip("s"))
    return None


def _with_retry(call, attempts: int = 5):
    """Run an API call, waiting and retrying on rate limits and transient errors.

    The free tier has per-minute quotas, so on a 429 we wait as long as the
    server asks (plus a second); otherwise we back off exponentially.
    """
    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as exc:
            if exc.code not in RETRYABLE_CODES or attempt == attempts - 1:
                raise
            suggested = _server_retry_delay(exc)
            wait = suggested + 1 if suggested is not None else 2 ** (attempt + 1)
            logger.warning("Gemini API error %s, retrying in %.0fs", exc.code, wait)
            time.sleep(wait)


def embed(texts: list[str], kind: str = "document") -> list[list[float]]:
    """Embed texts. kind is "document" for chunks or "query" for questions.

    gemini-embedding-2 does not accept task_type, so the task goes into the
    text itself as a prefix (per the Gemini docs). The older
    gemini-embedding-001 uses task_type instead.
    """
    use_task_type = "embedding-001" in config.EMBED_MODEL
    if use_task_type:
        task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        cfg = types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBED_DIM)
    else:
        prefix = "task: search result | query: " if kind == "query" else "title: none | text: "
        texts = [prefix + t for t in texts]
        cfg = types.EmbedContentConfig(output_dimensionality=config.EMBED_DIM)

    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        # Each text must be its own Content: a plain list of strings is treated
        # as one multi-part input and returns a single aggregated embedding.
        batch = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts[start : start + EMBED_BATCH_SIZE]]
        result = _with_retry(
            lambda: _get_client().models.embed_content(
                model=config.EMBED_MODEL, contents=batch, config=cfg
            )
        )
        if len(result.embeddings) != len(batch):
            raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(result.embeddings)}")
        vectors.extend(e.values for e in result.embeddings)
    return vectors


def generate(prompt: str, temperature: float = 0.0) -> str:
    """Plain text generation."""
    response = _with_retry(
        lambda: _get_client().models.generate_content(
            model=config.GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
    )
    return (response.text or "").strip()


def generate_json(prompt: str, schema: dict, temperature: float = 0.0) -> dict:
    """Generate JSON that follows a JSON Schema.

    Raises ValueError if the model output is not valid JSON, so callers can
    decide whether to retry.
    """
    response = _with_retry(
        lambda: _get_client().models.generate_content(
            model=config.GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
    )
    try:
        return json.loads(response.text or "")
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON: {exc}") from exc
