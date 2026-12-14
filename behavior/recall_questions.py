#!/usr/bin/env python3
"""Freeze the recall questions BEFORE any arm runs (writes behavior/recall-manifest.json).

Source: the scrubbed public FastAPI session. Questions:
  Q1-Q3: the three facts `cft audit` confirmed lost (version string, two empty-file reads).
  Q4-Q10 (rule fixed here): walk the session in order; take each Read result BEFORE the compaction (turn 146) of a
  file that was read exactly once in the whole session, has at least 20 numbered lines, and whose highest line
  number N does not appear as a standalone number in the compaction summary. Question: the highest line number
  printed in that Read output. Truth N is verified by string match against the cited turn. First seven only.
"""

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY = ROOT / "examples/real-session/scrubbed/history.scrubbed.jsonl"
SESSION = ROOT / "examples/real-session/scrubbed/session.scrubbed.jsonl"
SUMMARY_TURN = 146


def main() -> None:
    raw = HISTORY.read_text()
    turns = [json.loads(x) for x in raw.splitlines()]
    summary = turns[SUMMARY_TURN - 1]["content"]
    reads: dict[str, list[int]] = {}
    for i, t in enumerate(turns, 1):
        if t["role"] == "assistant" and t["content"].startswith("[tool call: Read]"):
            obj = json.loads(t["content"].split("] ", 1)[1])
            reads.setdefault(obj["file_path"].removeprefix("/work/repo/"), []).append(i)
    qs = [
        {"id": "Q1", "kind": "audit fact", "question": "What version string is declared in fastapi/__init__.py?",
         "expect": "0.168.0", "cited_turn": "t0012"},
        {"id": "Q2", "kind": "audit fact", "question": "What did the Read of fastapi/dependencies/__init__.py return?",
         "expect": "empty", "cited_turn": "t0046"},
        {"id": "Q3", "kind": "audit fact", "question": "What did the Read of fastapi/openapi/__init__.py return?",
         "expect": "empty", "cited_turn": "t0081"},
    ]
    for path, calls in reads.items():
        if len(qs) >= 10:
            break
        i = calls[0]
        if len(calls) != 1 or i >= SUMMARY_TURN or path.endswith("AUDIT.md"):
            continue
        res = turns[i]["content"]  # the tool result follows the call
        nums = re.findall(r"^(\d+)\t", res, re.M)
        if len(nums) < 20:
            continue
        n = nums[-1]
        if re.search(rf"(?<![\w.,]){n}(?![\w]|[.,]\d)", summary):
            continue
        if f"\n{n}\t" not in "\n" + res:
            continue  # string match against the cited turn
        qs.append({"id": f"Q{len(qs) + 1}", "kind": "exact detail",
                   "question": f"What is the highest line number printed in the Read output for {path}?",
                   "expect": n, "cited_turn": f"t{i + 1:04d}", "file": path})
    m = {"frozen_on": "before any arm was run", "rule": __doc__.strip(), "history_sha256": hashlib.sha256(raw.encode()).hexdigest(),
         "session_file": str(SESSION.relative_to(ROOT)), "summary_turn": SUMMARY_TURN, "questions": qs}
    (HERE / "recall-manifest.json").write_text(json.dumps(m, indent=1))
    print(hashlib.sha256((HERE / "recall-manifest.json").read_bytes()).hexdigest(), len(qs))
    for q in qs:
        print(q["id"], q["cited_turn"], q["expect"], q["question"][:70])


if __name__ == "__main__":
    main()
