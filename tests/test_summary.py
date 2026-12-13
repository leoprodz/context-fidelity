import pytest

from cft import diagnose, summary


def test_one_shared_summarizer_definition():
    assert diagnose.make_summarizer is summary.make_summarizer
    assert not hasattr(diagnose, "SUMMARY_INSTRUCTIONS")
    source = open(diagnose.__file__, encoding="utf-8").read()
    assert "Summarize the following" not in source


def test_summarizer_prompt_budget_and_cache():
    seen = []

    def call(model, messages, max_tokens=0):
        seen.append((model, messages, max_tokens))
        return {"text": "short summary"}

    summarize = summary.make_summarizer(call, "m", 777)
    assert summarize("hello") == summarize("hello") == "short summary"
    assert len(seen) == 1
    model, messages, budget = seen[0]
    assert model == "m" and budget == 777
    assert messages[0]["content"] == summary.SUMMARY_SYSTEM
    assert messages[1]["content"] == summary.SUMMARY_INSTRUCTIONS + "hello"


def test_empty_summary_raises():
    summarize = summary.make_summarizer(lambda *a, **k: {"text": " "}, "m", 10)
    with pytest.raises(RuntimeError, match="empty summary"):
        summarize("x")
