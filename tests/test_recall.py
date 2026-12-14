import io
import json

from cft import mcp, recall
from cft.scenario import Turn


def write_session(path, texts):
    recs = []
    for i, t in enumerate(texts):
        recs.append({"type": "user" if i % 2 == 0 else "assistant", "message": {"content": t}})
    path.write_text("\n".join(json.dumps(r) for r in recs))


def stub(answer):
    def chat(model, messages, max_tokens=0, reasoning_effort=None):
        stub.prompt = messages[-1]["content"]
        return {"text": json.dumps(answer), "usage": {"prompt_tokens": 9}, "seconds": 0.1, "finish_reason": "stop"}
    return chat


TURNS = [Turn("t0001", "user", "the limit is 77 items"), Turn("t0002", "assistant", "ok")]


def test_verify_statuses():
    good = {"answer": "77", "quotes": [{"turn": "t0001", "quote": "limit is 77"}]}
    assert recall.verify(good, TURNS)["status"] == "verified"
    bad = {"answer": "77", "quotes": [{"turn": "t0001", "quote": "limit is 78"}]}
    assert recall.verify(bad, TURNS)["status"] == "unsupported"
    mixed = {"answer": "77", "quotes": [good["quotes"][0], bad["quotes"][0]]}
    out = recall.verify(mixed, TURNS)
    assert out["status"] == "flagged" and len(out["dropped_quotes"]) == 1
    assert recall.verify({"abstain": True, "answer": ""}, TURNS)["status"] == "abstained"
    wrong_turn = {"answer": "77", "quotes": [{"turn": "t0002", "quote": "limit is 77"}]}
    assert recall.verify(wrong_turn, TURNS)["status"] == "unsupported"


def test_cli_prints_verified_answer_and_refuses_above_window(tmp_path, capsys, monkeypatch):
    f = tmp_path / "s.jsonl"
    write_session(f, ["the limit is 77 items", "noted"])
    chat = stub({"answer": "77", "quotes": [{"turn": "t0001", "quote": "limit is 77"}]})
    assert recall.main(["What is the limit?", "--session", str(f)], chat=chat) == 0
    out = capsys.readouterr()
    assert "ANSWER (verified): 77" in out.out and "[t0001]" in out.out and "Savant API" in out.err
    assert "the limit is 77 items" in stub.prompt  # the whole original text is sent
    monkeypatch.setattr(recall, "SAVANT_WINDOW", 5)
    assert recall.main(["q", "--session", str(f)], chat=chat) == 1
    assert "refuses" in capsys.readouterr().err


def test_cli_abstention_is_printed_as_such(tmp_path, capsys):
    f = tmp_path / "s.jsonl"
    write_session(f, ["hello", "hi"])
    assert recall.main(["q", "--session", str(f)], chat=stub({"abstain": True, "answer": "", "quotes": []})) == 0
    assert "ABSTAINED" in capsys.readouterr().out


def test_several_sessions_load_oldest_first_with_prefixed_ids(tmp_path):
    import os
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_session(a, ["from a"])
    write_session(b, ["from b"])
    os.utime(a, (2000, 2000))
    os.utime(b, (1000, 1000))
    turns = recall.load_sessions([a, b])
    assert [t.id for t in turns] == ["s1:t0001", "s2:t0001"] and turns[0].text == "from b"


def test_mcp_handshake_list_and_call(tmp_path):
    f = tmp_path / "s.jsonl"
    write_session(f, ["the code is K-91", "noted"])
    chat = stub({"answer": "K-91", "quotes": [{"turn": "t0001", "quote": "the code is K-91"}]})
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "recall", "arguments": {"question": "code?"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "unknown"},
    ]
    out = io.StringIO()
    mcp.serve(io.StringIO("\n".join(json.dumps(m) for m in msgs)), out, lambda: [f], chat)
    replies = {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}
    assert set(replies) == {1, 2, 3, 4, 5}  # the notification got no reply
    assert replies[1]["result"]["capabilities"] == {"tools": {}}
    assert [t["name"] for t in replies[2]["result"]["tools"]] == ["recall"]
    assert "ANSWER (verified): K-91" in replies[3]["result"]["content"][0]["text"]
    assert replies[4]["error"]["code"] == -32602 and replies[5]["error"]["code"] == -32601


def test_parse_answer_survives_fences_and_trailing_text():
    text = 'Here you go:\n```json\n{"answer": "5", "quotes": []}\n```\nHope that helps {not json}'
    assert recall.parse_answer(text)["answer"] == "5"
    assert recall.parse_answer("no json at all") == {}
