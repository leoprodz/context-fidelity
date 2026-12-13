"""Minimal SubQ API client (stdlib only). Never prints the key."""

import json
import os
import random
import time
import urllib.error
import urllib.request

API_URL = "https://api.subq.ai/v1/chat/completions"
DECISIONS_URL = "https://api.subq.ai/v1/systemone"
SAVANT = "subq-savant-1.4"
SNAP = "subq-snap-1.3"
DEFAULT_MAX_TOKENS = 32_000  # output budget; reasoning tokens count against it
PRICING_URL = "https://docs.subq.ai/markdown/using-the-api/models.md"
RETRY_STATUS = (429, 500, 502, 503, 504)
MAX_ATTEMPTS = 8
TIMEOUT = 900  # seconds per request; `locate` lowers it
# Replaced in tests. Sleeps this long between retries (seconds).
_sleep = time.sleep


def savant_is_free(fetch=None) -> bool:
    """True if the public models page still lists Savant text input as Free."""
    try:
        text = (fetch or _fetch_pricing)()
    except OSError:
        return False
    section = text.split("## SubQ Savant 1.4", 1)
    return len(section) == 2 and "Text input (Free)" in section[1][:1500]


def _fetch_pricing() -> str:
    with urllib.request.urlopen(PRICING_URL, timeout=30) as response:
        return response.read().decode(errors="replace")


def _post_once(url: str, body: dict) -> dict:
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        raise RuntimeError("SUBQ_API_KEY is not set")
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error


def _post(url: str, body: dict) -> dict:
    """POST with exponential backoff and jitter on HTTP 429 and 5xx."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return _post_once(url, body)
        except RuntimeError as error:
            retryable = any(str(error).startswith(f"HTTP {c}") for c in RETRY_STATUS)
            if not retryable or attempt == MAX_ATTEMPTS - 1:
                raise
            _sleep(min(120, 5 * 2**attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")


def chat(
    model: str, messages: list[dict], max_tokens: int = DEFAULT_MAX_TOKENS, reasoning_effort: str | None = None
) -> dict:
    body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    start = time.time()
    data = _post(API_URL, body)
    choice = data["choices"][0]
    return {
        "text": choice["message"]["content"] or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "seconds": round(time.time() - start, 2),
    }


def decide(model: str, state: str, questions: dict) -> dict:
    start = time.time()
    data = _post(DECISIONS_URL, {"model": model, "state": state, "questions": questions})
    return {
        "answers": data.get("answers", {}),
        "usage": data.get("usage", {}),
        "seconds": round(time.time() - start, 2),
    }
