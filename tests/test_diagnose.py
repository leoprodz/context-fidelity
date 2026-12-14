import json

import pytest

from cft import diagnose as d
from cft.scenario import Turn


def _turns(n=10, size=400):
    return [Turn(id=f"t{i:04d}", role="user", text=f"note {i} " + "x " * size) for i in range(n)]


def fake(full_ok=True, short_ok=True, calls=None):
    def call(model, messages, max_tokens=2000, reasoning_effort=None):
        text = messages[-1]["content"]
        if calls is not None:
            calls.append(text[:20])
        if text.startswith("FULL"):
            ok = full_ok
        elif text.startswith(("SUMMARY", "RETRIEVED")):
            ok = short_ok
        else:  # summarizer request
            return {"text": "summary", "usage": {}, "seconds": 0.0}
        return {"text": "The total is 1,830." if ok else "I think 605.",
                "usage": {"prompt_tokens": 5}, "seconds": 0.1}

    return call


def run(call, window=500, repeats=2):
    return d.run_diagnose(_turns(), "q?", "1830", None, window, repeats, call=call)


def test_verdict_lost_context():
    r = run(fake(full_ok=True, short_ok=False))
    assert r["verdict_key"] == "lost" and r["verdict"].startswith("LOST CONTEXT")
    assert "500" in r["verdict"]
    assert r["arms"]["Full"]["passes"] == 2 and r["arms"]["Compaction"]["passes"] == 0


def test_verdict_not_memory():
    r = run(fake(full_ok=False, short_ok=False))
    assert r["verdict"].startswith("NOT A MEMORY PROBLEM")


def test_verdict_not_context_sensitive():
    r = run(fake())
    assert r["verdict"].startswith("NOT CONTEXT-SENSITIVE at 500")


def test_error_gives_no_verdict_and_retries_429():
    state = {"n": 0}

    def flaky(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise RuntimeError("HTTP 429: slow down")
        return fake()(*a, **k)

    wrapped = d.with_retry(flaky, pause=lambda s: None)
    assert wrapped("m", [{"role": "user", "content": "FULL"}])["text"]

    def broken(*a, **k):
        raise RuntimeError("HTTP 500: boom")

    r = run(broken)
    assert r["verdict"] is None and r["arms"]["Full"]["errors"]


def test_matching():
    assert d.matches("Total: 1,830.", "1830", None)
    assert d.matches("1830", "1830", None)
    assert not d.matches("18300", "1830", None)
    assert not d.matches("The total is 605", "1830", None)
    assert d.matches("Use  the  RETRY budget", "retry budget", None)
    assert d.matches("port 8080", None, r"port\s+80\d\d")
    assert not d.matches("nothing", None, "port")


def test_history_loader(tmp_path):
    path = tmp_path / "h.jsonl"
    path.write_text('{"role":"user","content":"a"}\n\n{"role":"assistant","content":"b","x":1}\n')
    assert [t.text for t in d.load_history(path)] == ["a", "b"]
    path.write_text('{"role":"user","content":"a"}\nnot json\n')
    with pytest.raises(d.DiagnoseError, match=":2:"):
        d.load_history(path)
    path.write_text('{"role":"user","content":5}\n')
    with pytest.raises(d.DiagnoseError, match="content"):
        d.load_history(path)


def test_claude_session_adapter(tmp_path):
    records = [
        {"type": "file-history-snapshot", "snapshot": {}},
        {"type": "user", "message": {"role": "user", "content": "do the thing"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hidden"},
            {"type": "text", "text": "ok"},
            {"type": "tool_use", "id": "1", "name": "Bash", "input": {"command": "ls"}},
        ]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "1", "content": [{"type": "text", "text": "a.py"}]},
        ]}},
        {"type": "mystery", "x": 1},
        {"type": "user", "message": 7},
    ]
    path = tmp_path / "s.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\ngarbage{\n")
    turns = d.load_claude_session(path)
    assert [t.role for t in turns] == ["user", "assistant", "assistant", "tool"]
    assert turns[2].text.startswith("[tool call: Bash]") and "ls" in turns[2].text
    assert turns[3].text == "a.py"
    assert all("hidden" not in t.text for t in turns)


def test_over_window_guard(tmp_path, capsys, monkeypatch):
    path = tmp_path / "h.jsonl"
    path.write_text('{"role":"user","content":"x"}\n')
    monkeypatch.setattr(d, "SAVANT_WINDOW", 1)

    def boom(*a, **k):
        raise AssertionError("must not call the model")

    monkeypatch.setattr(d, "chat", boom)
    code = d.main(["--history", str(path), "--question", "q", "--expect", "1"])
    assert code == 1 and "cannot be replayed" in capsys.readouterr().err


def test_main_writes_json_and_exits_zero_on_verdict(tmp_path, capsys, monkeypatch):
    path = tmp_path / "h.jsonl"
    path.write_text("\n".join(json.dumps({"role": "user", "content": "w " * 800}) for _ in range(6)))
    monkeypatch.setattr(d, "chat", fake(full_ok=True, short_ok=False))
    code = d.main(["--history", str(path), "--question", "q", "--expect", "1830",
                   "--window", "1500", "--repeats", "1", "--out", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert code == 0 and "LOST CONTEXT" in out
    assert json.loads((tmp_path / "out" / "diagnose.json").read_text())["verdict_key"] == "lost"


def test_empty_answers_are_their_own_outcome_and_budget_is_passed():
    seen = []

    def call(model, messages, max_tokens=0, **kw):
        seen.append(max_tokens)
        if messages[-1]["content"].startswith("FULL"):
            return {"text": "", "finish_reason": "length", "usage": {}, "seconds": 0.1}
        return {"text": "summary", "usage": {}, "seconds": 0.1}

    r = d.run_diagnose(_turns(), "q?", "1830", None, 500, 2, call=call, max_tokens=1234)
    assert r["arms"]["Full"]["empty"] == 2 and r["arms"]["Full"]["passes"] == 0
    assert r["verdict_key"] == "model" and r["max_tokens"] == 1234
    assert set(seen) == {1234}
    assert "empty: output budget" in d.render_table(r)


def test_matches_abstention_containing_expected_value_fails():
    from cft.diagnose import matches

    assert not matches("I cannot determine the result; it might be 0.168.0 but I do not know.", "0.168.0", None)
    assert not matches("Not enough information to say whether the file was empty.", "empty", None)
    assert not matches("No puedo determinar con certeza si el archivo estaba vacío.", "empty", None)
    assert not matches("The value is unknown (maybe 42).", "42", None)
    assert matches("The version is 0.168.0.", "0.168.0", None)


def test_matches_spanish_answer_and_accents_pass():
    from cft.diagnose import matches

    assert matches("Devolvió un aviso: el archivo existe pero está vacío.", "empty", None)
    assert matches("La cadena de versión declarada es __version__ = \"0.168.0\".", "0.168.0", None)
    assert matches("El ARCHIVO es Configuración.py", "configuracion.py", None)
