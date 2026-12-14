import json

from cft import locate as lo
from cft.scenario import Turn

QUESTION = "what is the rule?"


def turns(n=24, size=100):
    out = []
    for i in range(1, n + 1):
        out.append(Turn(id=f"t{i:04d}", role="user", text=f"note {i} " + "x " * size))
    return out


def fake(needed, flaky_first=None, log=None):
    """Answers correctly when every needed turn id is in the prompt. Short policies get the
    same rule, so pinned context passes and an unpinned one passes only if it kept them."""
    seen = {}

    def call(model, messages, max_tokens=0, reasoning_effort=None):
        text = messages[-1]["content"]
        if log is not None:
            log.append(text[:12])
        if not text.startswith(("FULL", "SUMMARY", "RETRIEVED", "PINNED")):
            return {"text": "summary", "usage": {}, "seconds": 0.0}
        ok = all(f"[{n}]" in text for n in needed)
        if flaky_first and f"[{flaky_first}]" not in text:
            seen[text] = seen.get(text, 0) + 1
            ok = ok and seen[text] > 1  # the first failure does not reproduce
        return {"text": "42" if ok else "unknown", "usage": {"prompt_tokens": 10}, "seconds": 0.0}

    return call


def go(tmp_path, needed, **kw):
    t = turns()
    for item in t:
        if item.id in needed:
            item.text = "rule " + item.text
    call = fake(needed, kw.pop("flaky_first", None))
    return lo.run_locate(t, QUESTION, "42", None, kw.pop("window", 1500), kw.pop("policy", "both"),
                         kw.pop("repeats", 2), kw.pop("max_calls", 60), kw.pop("segments", 8),
                         call, tmp_path / "out", concurrency=2, **kw)


def test_pinpoint_one_turn(tmp_path):
    r = go(tmp_path, ["t0003"])
    assert r["classification"] == "PINPOINT"
    assert [p["index"] for p in r["pins"]] == [3]
    assert r["pins"][0]["excerpt"].startswith("rule note 3")
    assert r["sufficiency"]["pass"] is True
    retrieval, comp = r["policies"]
    # BM25 finds "rule" in the question, so retrieval keeps the turn and already passes
    assert retrieval["kept"] == [3] and retrieval["after"] is None
    # compaction keeps only the recent turns: turn 3 is missed, the pin repairs it
    assert comp["missed"] == [3] and comp["before"]["passes"] == 0
    assert comp["after"]["passes"] == comp["after"]["repeats"] == 2
    text = lo.render(r, 1500, tmp_path)
    assert "PIN THESE TURNS: 3" in text and "FIX VERIFIED 2/2" in text
    assert len(text.splitlines()) <= 25


def test_two_turns(tmp_path):
    r = go(tmp_path, ["t0003", "t0020"])
    assert r["classification"] == "PINPOINT"
    assert [p["index"] for p in r["pins"]] == [3, 20]
    assert r["search"]["load_bearing_segments"] == 2


def test_spread(tmp_path):
    r = go(tmp_path, [f"t{i:04d}" for i in range(1, 25, 2)], policy="retrieval")
    assert r["classification"] == "SPREAD" and "pins" not in r
    assert r["search"]["calls"] <= 16  # level 0 only, plus confirmations
    text = lo.render(r, 1500, tmp_path)
    assert "SPREAD" in text and "no short list of turns to pin" in text and "%" not in text


def test_unstable_failure_is_not_load_bearing(tmp_path):
    r = go(tmp_path, [], flaky_first="t0005")
    assert r["classification"] == "NONE"
    assert r["unstable"], "a failure that does not reproduce is recorded as unstable"
    assert any(n["status"] == "unstable" for n in r["search"]["nodes"])


def test_budget_exhaustion_narrows_only(tmp_path):
    r = go(tmp_path, ["t0011"], max_calls=10, policy="compaction")
    assert r["search"]["calls"] <= 10 and r["search"]["exhausted"] is True
    assert r["classification"] == "PINPOINT"
    covered = {i for p in r["pins"] for i in [p["index"]]} | {
        i for a, b in r["unresolved"] for i in range(a, b + 1)}
    assert 11 in covered


def test_gate_failure_stops(tmp_path):
    calls = []
    t = turns()
    r = lo.run_locate(t, QUESTION, "42", None, 1500, "both", 2, 60, 8, fake(["t9999"], log=calls),
                      tmp_path / "out", concurrency=2)
    assert r["classification"] == "NOT A MEMORY PROBLEM" and len(calls) == 2
    assert "NOT A MEMORY PROBLEM" in lo.render(r, 1500, tmp_path)


def test_resume_reuses_the_log(tmp_path):
    first = go(tmp_path, ["t0011"], policy="retrieval")
    second = go(tmp_path, ["t0011"], policy="retrieval")
    assert second["totals"]["model_calls"] == 0
    assert [p["index"] for p in second["pins"]] == [p["index"] for p in first["pins"]]
    lines = (tmp_path / "out" / "calls.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["kind"] == "header" and json.loads(lines[1])["key"]


def test_segments_cover_history_in_order():
    t = turns(30)
    segs = lo.split_segments(t, 8)
    assert segs[0][0] == 0 and segs[-1][1] == 30
    assert all(a[1] == b[0] for a, b in zip(segs, segs[1:], strict=False))


def test_cli_wiring_and_free_guard(tmp_path, capsys, monkeypatch):
    path = tmp_path / "h.jsonl"
    path.write_text("\n".join(json.dumps({"role": "user", "content": "w " * 50}) for _ in range(4)))
    monkeypatch.setattr(lo, "savant_is_free", lambda: False)
    code = lo.main(["--history", str(path), "--question", "q", "--expect", "1",
                    "--require-free", "--out", str(tmp_path / "o")])
    assert code == 1 and "not listed as Free" in capsys.readouterr().err


def test_budget_too_small_to_reach_a_turn_skips_repair(tmp_path):
    r = go(tmp_path, ["t0011"], max_calls=9, policy="retrieval")
    assert r["classification"] == "PINPOINT" and not r["pins"] and r["unresolved"]
    assert "repair_skipped" in r and "policies" not in r
    assert "narrowed only" in lo.render(r, 1500, tmp_path)
