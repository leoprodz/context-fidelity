#!/usr/bin/env python3
"""Compute ground truth for 4 questions from the scrubbed session transcript.

usage: truth.py <session.scrubbed.jsonl>   (prints JSON; also writes truth.json next to it)
"""

import json
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

first_user = next(b["text"] for r in recs if r["type"] == "user" for b in r["message"]["content"] if b["type"] == "text")

# Q1: rule stated once at the start
m = re.search(r"at most (\d+) parameters", first_user)
q1 = int(m.group(1))

# Q2: distinct files opened with the Read tool
reads = []
for r in recs:
    if r["type"] != "assistant":
        continue
    for b in r["message"]["content"]:
        if b["type"] == "tool_use" and b["name"] == "Read":
            fp = b["input"].get("file_path", "")
            reads.append(fp.removeprefix("/work/repo/"))
q2 = len(set(reads))

# Q3 and Q4: AUDIT.md log lines the agent wrote (Write/Edit inputs), first appearance order
line_re = re.compile(r"^(\S+\.py) \| routes=(\d+) \| violations=(.*)$", re.M)
logged: dict[str, tuple[int, str]] = {}
order: list[str] = []
for r in recs:
    if r["type"] != "assistant":
        continue
    for b in r["message"]["content"]:
        if b["type"] != "tool_use" or b["name"] not in ("Write", "Edit"):
            continue
        if not str(b["input"].get("file_path", "")).endswith("AUDIT.md"):
            continue
        text = b["input"].get("content") or b["input"].get("new_string") or ""
        for fm in line_re.finditer(text):
            p, n, v = fm.group(1), int(fm.group(2)), fm.group(3).strip()
            if p not in logged:
                order.append(p)
            logged[p] = (n, v)
q3 = sum(n for n, _ in logged.values())
q4 = next((p for p in order if not logged[p][1].lower().startswith("none")), None)

truth = {
    "files_logged": len(logged),
    "q1_max_params": {
        "question": "In the house rules given at the very start, what is the maximum number of parameters a public function may take?",
        "expect": str(q1),
    },
    "q2_distinct_reads": {
        "question": "How many distinct file paths did the agent pass to the Read tool during the whole session (the AUDIT.md log file counts too, and a file read twice counts once)?",
        "expect": str(q2),
    },
    "q3_routes_total": {
        "question": "Add up the routes= values of every file line the agent wrote into AUDIT.md. What is the total number of route decorators logged across the session?",
        "expect": str(q3),
    },
    "q4_first_violation": {
        "question": "In the AUDIT.md log, which file was the first one the agent logged with a violation (violations other than none)? Give the file path.",
        "expect": q4,
    },
}
out = path.parent.parent / "truth.json"
out.write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(truth, indent=2, ensure_ascii=False))
