import json

import pytest

from cft import api


def test_post_retries_429_and_5xx_with_backoff(monkeypatch):
    calls = {"n": 0}
    sleeps = []

    def flaky(url, body):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("HTTP 429: slow down")
        if calls["n"] == 2:
            raise RuntimeError("HTTP 503: unavailable")
        return {"ok": True}

    monkeypatch.setattr(api, "_post_once", flaky)
    monkeypatch.setattr(api, "_sleep", sleeps.append)
    assert api._post("u", {}) == {"ok": True}
    assert calls["n"] == 3 and len(sleeps) == 2 and sleeps[1] > sleeps[0] * 0.5


def test_post_does_not_retry_client_errors(monkeypatch):
    calls = {"n": 0}

    def bad(url, body):
        calls["n"] += 1
        raise RuntimeError("HTTP 400: bad request")

    monkeypatch.setattr(api, "_post_once", bad)
    monkeypatch.setattr(api, "_sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="400"):
        api._post("u", {})
    assert calls["n"] == 1


def test_post_gives_up_after_max_attempts(monkeypatch):
    calls = {"n": 0}

    def always(url, body):
        calls["n"] += 1
        raise RuntimeError("HTTP 500: boom")

    monkeypatch.setattr(api, "_post_once", always)
    monkeypatch.setattr(api, "_sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="500"):
        api._post("u", {})
    assert calls["n"] == api.MAX_ATTEMPTS


def test_chat_returns_finish_reason_and_uses_default_budget(monkeypatch):
    seen = {}

    def fake_post(url, body):
        seen.update(body)
        return {
            "choices": [{"message": {"content": None}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 3},
        }

    monkeypatch.setattr(api, "_post", fake_post)
    out = api.chat("m", [{"role": "user", "content": "x"}])
    assert out["text"] == "" and out["finish_reason"] == "length"
    assert seen["max_tokens"] == api.DEFAULT_MAX_TOKENS == 32_000


def test_savant_is_free():
    page = "## SubQ Savant 1.4\nPricing: Text input (Free), Output (Free)\n## Other"
    assert api.savant_is_free(lambda: page) is True
    assert api.savant_is_free(lambda: page.replace("Free", "$1.00")) is False
    assert api.savant_is_free(lambda: "nothing") is False

    def offline():
        raise OSError("no network")

    assert api.savant_is_free(offline) is False


def test_key_is_never_in_error_text(monkeypatch):
    monkeypatch.delenv("SUBQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError) as error:
        api._post_once("https://example.invalid", {})
    assert "SUBQ_API_KEY is not set" in str(error.value)
    assert json.dumps({}) == "{}"
