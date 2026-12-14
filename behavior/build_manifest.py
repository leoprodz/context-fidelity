#!/usr/bin/env python3
"""Freeze the behavior cases BEFORE any arm runs.

Source: examples/real-session/scrubbed/history.scrubbed.jsonl (a real Claude Code audit of the public FastAPI repo).
Selection rule (fixed in code, in this order):
  1. Only files the agent opened with one full Read, after the compaction (turn 146), that parse as Python.
  2. Keep a file only when the house-rule reading it needs is session-specific: it has a decorator such as
     exception_handler / on_event / middleware that looks like a route but is not one, or webhook decorators,
     or a rule 1 / rule 2 / rule 3 violation.
  3. Take the first eight in session order. No case is added, dropped or reordered after this file is written.
Each case: history up to the turn before the Read call, the same task for every arm (the file text is in the
task), evidence turn ids, and an executable checker (behavior/checker.py). The checker agrees with the agent's own
real log line on every one of the 450 parseable logged files; cases are kept only if it agrees here too.
usage: build_manifest.py > writes behavior/manifest.json and prints its sha256
"""

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from checker import ROUTE_NAMES, analyse  # noqa: E402

ROOT = HERE.parent
HISTORY = ROOT / "examples/real-session/scrubbed/history.scrubbed.jsonl"
SUMMARY_TURN = 146
WINDOW = 200_000
TASK = (
    "AUDIT CONTINUATION. You are the agent of this session. The next file you opened is `{path}`. Its content, "
    "exactly as the Read tool returned it, is below. Using the house rules and every convention established "
    "earlier in this session, write the one AUDIT.md log line for this file, in the session's exact format:\n"
    "<file path> | routes=<number> | violations=<none, or rule number and function or import name>\n"
    "Answer with that single line and nothing else.\n\n--- BEGIN FILE ---\n{text}\n--- END FILE ---"
)
LOG_LINE = re.compile(r"^(\S+\.py) \| routes=(\d+) \| violations=(.*)$", re.M)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    raw = HISTORY.read_text()
    turns = [json.loads(line) for line in raw.splitlines()]
    reads: dict[str, tuple[int, str, str]] = {}  # path -> (read call turn, stripped text, raw tool result)
    for i, t in enumerate(turns, 1):
        if t["role"] == "assistant" and t["content"].startswith("[tool call: Read]"):
            obj = json.loads(t["content"].split("] ", 1)[1])
            path = obj["file_path"].removeprefix("/work/repo/")
            if obj.get("offset") or obj.get("limit") or path in reads:
                continue
            res = turns[i]["content"]
            lines = res.split("\n")
            if not all(re.match(r"^\d+\t", x) for x in lines[:3] if x):
                continue
            reads[path] = (i, "\n".join(re.sub(r"^\d+\t", "", x, count=1) for x in lines), res)
    logged: dict[str, tuple[int, int, str]] = {}  # path -> (write turn, routes, violations)
    for i, t in enumerate(turns, 1):
        if t["role"] == "assistant" and t["content"].startswith(("[tool call: Edit]", "[tool call: Write]")):
            try:
                obj = json.loads(t["content"].split("] ", 1)[1])
            except ValueError:
                continue
            for m in LOG_LINE.finditer(obj.get("new_string") or obj.get("content") or ""):
                logged.setdefault(m.group(1), (i, int(m.group(2)), m.group(3)))
    summary_text = turns[SUMMARY_TURN - 1]["content"]

    def features(text: str, a: dict) -> list[str]:
        out = []
        if re.search(r"@\w+\.(exception_handler|middleware|on_event)\b", text):
            out.append("non-route decorator")
        if "webhooks." in text and a["routes"]:
            out.append("webhook decorators")
        out += [f"rule{n} violation" for n in (1, 2, 3) if a[f"rule{n}"]]
        return out

    candidates = []
    for path, (i, text, res) in sorted(reads.items(), key=lambda kv: kv[1][0]):
        if i <= SUMMARY_TURN or path.endswith("AUDIT.md") or path not in logged:
            continue
        try:
            a = analyse(text)
        except SyntaxError:
            continue
        feats = features(text, a)
        _, r, v = logged[path]
        none = v.startswith("none")
        if feats and a["routes"] == r and none == (not (a["rule1"] or a["rule2"] or a["rule3"])):
            candidates.append((i, path, text, res, feats, a))

    cases = []
    for n, (i, path, text, res, feats, a) in enumerate(candidates[:8], 1):
        cutoff = i - 1
        task = TASK.format(path=path, text=res)
        evidence = [{"turn": 1, "what": "house rules, stated once, including what counts as a route decorator"}]
        key = "exception_handler|middleware|on_event" if "non-route decorator" in feats else None
        if key and re.search(key, summary_text):
            evidence.append({"turn": SUMMARY_TURN, "what": "compaction summary: those decorators are not routes"})
        # precedents before the cutoff: an earlier single-page read with the same feature and its log write
        for p2, (i2, t2, _) in sorted(reads.items(), key=lambda kv: kv[1][0]):
            if i2 >= cutoff:
                break
            if key and re.search(r"@\w+\.(" + key + r")\b", t2) and p2 in logged and logged[p2][0] < cutoff:
                evidence.append({"turn": i2 + 1, "what": f"earlier read of {p2} (same decorator kind)"})
                evidence.append({"turn": logged[p2][0], "what": f"its log line: {p2}"})
                break
        cases.append({
            "id": f"B{n}", "file": path, "features": feats, "cutoff_turn": cutoff, "read_call_turn": i,
            "history_turns": cutoff, "task_sha256": sha(task), "task": task,
            "evidence_turns": evidence,
            "separated_fragments": len({e["turn"] for e in evidence}) >= 2,
            "expected": {"routes": a["routes"], "rule1": a["rule1"], "rule2": a["rule2"], "rule3": a["rule3"]},
            "agent_real_log_line": f"{path} | routes={logged[path][1]} | violations={logged[path][2]}",
        })
    manifest = {
        "frozen_on": "before any arm was run",
        "selection_rule": __doc__.split("Selection rule")[1].split("Each case")[0].strip(),
        "source_history": "examples/real-session/scrubbed/history.scrubbed.jsonl",
        "source_history_sha256": sha(raw), "history_turns": len(turns), "summary_turn": SUMMARY_TURN,
        "window_tokens": WINDOW, "checker_sha256": sha((HERE / "checker.py").read_text()),
        "route_names": sorted(ROUTE_NAMES), "candidates_found": len(candidates), "cases": cases,
    }
    out = HERE / "manifest.json"
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(sha(out.read_text()), len(cases), "cases of", len(candidates), "candidates")
    for c in cases:
        print(c["id"], c["file"], c["cutoff_turn"], c["features"], [e["turn"] for e in c["evidence_turns"]])


if __name__ == "__main__":
    main()
