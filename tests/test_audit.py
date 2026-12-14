import json

from cft import audit as au
from cft.scenario import Turn

SUMMARY = au.SUMMARY_MARKER + " that ran out of context.\nSummary: rule A applies. Limit is high."


def session(n_before=12, n_after=8):
    turns = [Turn(f"t{i:04d}", "user" if i % 2 else "assistant", f"note {i} " + "word " * 40)
             for i in range(1, n_before + 1)]
    turns[2].text = "RULE: never touch the zeta file, and the limit is 77 items. " + turns[2].text
    turns[4].text = "we decided to use the blue palette. " + turns[4].text
    turns[6].text = "the budget code is K-91. " + turns[6].text
    turns.append(Turn(f"t{n_before + 1:04d}", "user", SUMMARY))
    turns += [Turn(f"t{n_before + 1 + j:04d}", "assistant", f"later {j} " + "word " * 40) for j in range(1, n_after + 1)]
    return turns


PROPOSAL = [
    {"turn": "t0003", "quote": "never touch the zeta file", "summary_says": "nothing",
     "question": "Which file must never be touched?", "answer": "zeta"},
    {"turn": "t0005", "quote": "blue palette", "summary_says": "nothing",
     "question": "Which palette was chosen?", "answer": "blue"},
    {"turn": "t0007", "quote": "the budget code is K-92", "summary_says": "nothing",  # bad quote
     "question": "Budget code?", "answer": "K-91"},
    {"turn": "t0002", "quote": "word word", "summary_says": "rule A", "question": "What rule?", "answer": "rule A"},
    {"turn": "t0007", "quote": "budget code is K-91", "summary_says": "nothing",
     "question": "What is the budget code?", "answer": "K-91"},
    {"turn": "t0003", "quote": "limit is 77", "summary_says": "high", "question": "What limit?", "answer": "77"},
    {"turn": "t0001", "quote": "note 1", "question": "", "answer": "x"},  # malformed
]


def fake(proposal=PROPOSAL, log=None):
    """Answers a check only when the needed marker is visible; the proposal call returns JSON."""
    def call(model, messages, max_tokens=0, reasoning_effort=None):
        text = messages[-1]["content"]
        if log is not None:
            log.append(text[:12])
        if text.startswith("Task: list"):
            return {"text": "```json\n" + json.dumps(proposal) + "\n```", "usage": {"prompt_tokens": 5},
                    "seconds": 0.1, "finish_reason": "stop"}
        asked = text.rsplit("FINAL USER QUESTION:", 1)[1]
        table = {"Which file": ("never touch the zeta", "zeta"), "Which palette": ("blue palette", "blue"),
                 "What is the budget code": ("K-91", "K-91"), "What limit": ("77 items", "77")}
        for q, (marker, ans) in table.items():
            if q in asked:
                return {"text": ans if marker in text.split("FINAL USER QUESTION:")[0] else "unknown",
                        "usage": {"prompt_tokens": 7}, "seconds": 0.2, "finish_reason": "stop"}
        return {"text": "unknown", "usage": {"prompt_tokens": 7}, "seconds": 0.2}
    return call


def test_split_finds_marker_and_sizes():
    before, summary, after = au.split_session(session())
    assert len(before) == 12 and summary.id == "t0013" and len(after) == 8


def test_split_without_compaction_is_an_error():
    import pytest
    with pytest.raises(au.AuditError):
        au.split_session(session()[:12])


def test_check_items_counts_each_drop():
    turns = session()
    before, summary, _ = au.split_session(turns)
    checked = au.check_items(PROPOSAL, before, summary.text)
    assert checked["proposed"] == 7
    assert checked["dropped"] == {"malformed": 1, "quote_not_in_turn": 1, "answer_in_summary": 1, "duplicate": 0}
    assert [k["answer"] for k in checked["kept"]] == ["zeta", "blue", "K-91", "77"]


def test_number_answer_is_not_found_inside_other_numbers():
    assert au._in_text("6", "limit is 6 items")
    assert not au._in_text("6", "year 2026 and 16")


def test_parse_items_rejects_text_without_json():
    import pytest
    with pytest.raises(au.AuditError):
        au.parse_items("sorry, no list")


def test_run_audit_classifies_and_verifies_fix(tmp_path):
    turns = session()
    r = au.run_audit(turns, None, 100_000, 2, fake(), tmp_path / "out", concurrency=2)
    verdicts = {i["answer"]: i["verdict"] for i in r["items"]}
    assert verdicts == {"zeta": "confirmed lost", "blue": "confirmed lost", "K-91": "confirmed lost", "77": "confirmed lost"}
    assert r["counts"]["fix_verified"] == 4
    assert all(i["pin"]["turn"] for i in r["items"])
    text = au.render(r, tmp_path / "out")
    assert "PIN THESE TURNS: t0003, t0005, t0007, t0003" in text and "FIX VERIFIED 2/2" in text
    lines = (tmp_path / "out" / "calls.jsonl").read_text().splitlines()
    assert len(lines) == r["totals"]["model_calls"] == 1 + 4 * 4 + 4 * 2


def test_not_lost_when_after_turns_repeat_the_fact(tmp_path):
    turns = session()
    turns[-1].text = "reminder: never touch the zeta file. " + turns[-1].text
    r = au.run_audit(turns, None, 100_000, 2, fake(), tmp_path / "out", concurrency=2)
    verdicts = {i["answer"]: i["verdict"] for i in r["items"]}
    assert verdicts["zeta"] == "not lost" and verdicts["blue"] == "confirmed lost"


def test_window_too_small_for_after_keeps_summary_only(tmp_path):
    turns = session()
    r = au.run_audit(turns, None, 100, 1, fake(), tmp_path / "out", concurrency=1)
    assert r["counts"]["confirmed lost"] == 4


def test_not_answerable_when_whole_history_misses(tmp_path):
    p = [dict(PROPOSAL[0], question="Name the forbidden one.", answer="zeta")]  # question the fake cannot match
    r = au.run_audit(session(), None, 100_000, 2, fake(p), tmp_path / "out", concurrency=1)
    assert r["items"][0]["verdict"] == "not answerable"
    assert "Nothing to pin" in au.render(r, tmp_path / "out")


def test_429_waits_then_retries(tmp_path):
    waits, state = [], {"n": 0}
    inner = fake()

    def flaky(model, messages, **kw):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("HTTP 429: busy")
        return inner(model, messages, **kw)

    r = au.run_audit(session(), None, 100_000, 1, flaky, tmp_path / "out", concurrency=1, wait=waits.append)
    assert waits == [au.RATE_LIMIT_WAIT] and r["totals"]["retries"] == ["HTTP 429, waited 40 s"]
    assert r["counts"]["error"] == 0


def test_resume_reuses_logged_answers(tmp_path):
    out = tmp_path / "out"
    au.run_audit(session(), None, 100_000, 1, fake(), out, concurrency=1)
    log = []
    au.run_audit(session(), None, 100_000, 1, fake(log=log), out, concurrency=1)
    assert log == []


def test_cli_history_flags(tmp_path, capsys, monkeypatch):
    hist = tmp_path / "h.jsonl"
    hist.write_text("\n".join(json.dumps({"role": t.role, "content": t.text}) for t in session()))
    monkeypatch.setattr(au, "chat", fake())
    assert au.main(["--history", str(hist), "--summary-turn", "13", "--out", str(tmp_path / "o"), "--concurrency", "1",
                    "--repeats", "1"]) == 0
    assert "RESULT: 4 confirmed lost" in capsys.readouterr().out
    assert (tmp_path / "o" / "audit.json").exists()


def test_rescore_marks_abstention_as_failed_fix(tmp_path):
    def rec(kind, n, text):
        return {"key": f"{kind}:0:{kind}:{n}:x", "kind": kind, "item": 0, "answer": text}

    item = {"turn": "t1", "quote": "q", "question": "?", "answer": "0.168.0", "summary_says": "nothing",
            "a": {"passes": 0, "repeats": 2, "errors": 0}, "b": {"passes": 2, "repeats": 2, "errors": 0}}
    result = {"items": [item], "counts": {}}
    (tmp_path / "audit.json").write_text(json.dumps(result))
    rows = [rec("a", 0, "no idea"), rec("a", 1, "no idea"), rec("b", 0, "It is 0.168.0"), rec("b", 1, "0.168.0"),
            rec("fix", 0, "It is 0.168.0"), rec("fix", 1, "I cannot determine it; maybe 0.168.0")]
    (tmp_path / "calls.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    out = au.rescore(tmp_path)["items"][0]
    assert out["verdict"] == "confirmed lost"
    assert out["fix"]["passes"] == 1 and out["fix_verified"] is False


def test_restore_note_splits_verified_and_unverified():
    def it(turn, ok):
        return {"turn": turn, "quote": f"quote {turn}", "question": f"Q {turn}?", "answer": f"A{turn}",
                "verdict": "confirmed lost", "fix_verified": ok}

    items = [it("t0001", True), it("t0002", False), it("t0003", None),
             {"turn": "t0004", "quote": "x", "question": "n", "answer": "n", "verdict": "unstable"}]
    note = au.restore_note({"items": items})
    head, _, rest = note.partition("## Lost, fix not verified")
    assert "t0001" in head and "t0002" not in head
    assert "t0002" in rest and "t0003" in rest and "t0004" not in note
    assert "whole history" in note and 'Exact quote from turn t0001: "quote t0001"' in note


def test_latest_session_picks_newest_and_ignores_subfolders(tmp_path):
    import os
    import pytest

    old, new = tmp_path / "proj-a" / "old.jsonl", tmp_path / "proj-b" / "new.jsonl"
    deep = tmp_path / "proj-a" / "sub" / "agent.jsonl"
    for f, t in ((old, 1000), (new, 2000), (deep, 3000)):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
        os.utime(f, (t, t))
    assert au.latest_session(tmp_path) == new
    with pytest.raises(au.AuditError):
        au.latest_session(tmp_path / "missing")
