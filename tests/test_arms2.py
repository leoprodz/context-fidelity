from cft.arms import chunk_turns, hybrid_arm, hybrid_pick, rrf_fuse
from cft.probe import Probe
from cft.rolling import EMPTY_SUMMARY, RollingSummarizer, take_piece
from cft.scenario import Scenario, Turn
from cft.tokens import token_estimate


def _turns(n=30, size=400):
    return [
        Turn(id=f"t{i:04d}", role="user", text=(f"line {i} word " * size + "\n") * 3)
        for i in range(1, n + 1)
    ]


def test_take_piece_respects_cap_and_cuts_long_lines():
    text = "aaaa bbbb\n" * 100
    end = take_piece(text, 0, 50)
    assert 0 < end < len(text) and token_estimate(text[:end]) <= 50
    long = "x" * 4000 + "\n"
    assert take_piece(long, 0, 100) == 400  # one line larger than the cap is cut


def test_rolling_never_exceeds_window_and_chains_summary():
    seen = []

    def call(model, messages, max_tokens=0):
        seen.append(messages[1]["content"])
        return {"text": f"S{len(seen)} " + "k " * 300, "usage": {"prompt_tokens": 1},
                "finish_reason": "stop", "seconds": 0.0}

    text = "".join(t.text for t in _turns())
    roller = RollingSummarizer(call, "m", window=8_000, piece_tokens=4_000, max_tokens=999)
    summary = roller(text)
    assert len(seen) == len(roller.steps) > 3
    assert all(token_estimate(prompt) * 1.15 <= 8_000 for prompt in seen)
    assert EMPTY_SUMMARY in seen[0] and "S1 " in seen[1] and summary.startswith(f"S{len(seen)} ")
    assert roller(text) == summary and len(seen) == len(roller.steps)  # memoized
    # every character of the history went into exactly one piece
    assert "".join(p.split("NEXT SEGMENT OF THE HISTORY:\n", 1)[1] for p in seen) == text


def test_rolling_resumes_from_cache(tmp_path):
    calls = []

    def call(model, messages, max_tokens=0):
        calls.append(1)
        return {"text": "sum", "usage": {}, "finish_reason": "stop", "seconds": 0.0}

    text = "abc def\n" * 2000
    for _ in range(2):
        RollingSummarizer(call, "m", window=2_000, piece_tokens=1_000, cache_dir=tmp_path, salt="a")(text)
    first = len(calls)
    assert first > 1
    RollingSummarizer(call, "m", window=2_000, piece_tokens=1_000, cache_dir=tmp_path, salt="b")(text)
    assert len(calls) == 2 * first  # a different repeat is a different chain


def test_rolling_empty_summary_raises():
    import pytest

    roller = RollingSummarizer(lambda *a, **k: {"text": " ", "finish_reason": "length"}, "m")
    with pytest.raises(RuntimeError, match="empty summary"):
        roller("some history\n")


def test_rrf_fuse_prefers_items_high_in_both_lists():
    fused = rrf_fuse([["a", "b", "c"], ["c", "b", "d"]])
    assert fused[:2] == ["c", "b"] and set(fused) == {"a", "b", "c", "d"}


def test_hybrid_picks_embedding_only_hit_within_budget():
    scenario = Scenario(id="s", family="t", source={}, turns=_turns(12, 50), constraints=[])
    chunks = chunk_turns(scenario.turns, 4000)
    target = chunks[7].id  # nothing in the question matches it by keywords
    probe = Probe("p", "s", "aggregation", "zzzzqqqq unrelated", "1", [])
    picked = hybrid_pick(scenario.turns, probe.question, [target], budget=2_000)
    assert [c.id for c in picked] == [target]
    messages = hybrid_arm(scenario, probe, [target], budget=2_000)
    assert "FINAL USER QUESTION" in messages[1]["content"] and "line 8 word" in messages[1]["content"]
