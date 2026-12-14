#!/usr/bin/env python3
"""Aggregate results/arms2/*/results.json into the arms2 table (markdown) and step tables."""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/arms2")
QUESTIONS = [("p6", "p6"), ("p8r", "p8r"), ("real", "q2_distinct_reads"), ("real", "q3_routes_total")]
ARMS = [("rolling64", "Rolling summary 64K"), ("hybrid64", "Hybrid retrieval 64K"),
        ("hybrid128", "Hybrid retrieval 128K")]


def med(values):
    values = [v for v in values if v is not None]
    return f"{statistics.median(values):,.0f}" if values else "-"


def main():
    cells = {}
    for name in {n for n, _ in QUESTIONS}:
        for c in json.loads((ROOT / name / "results.json").read_text()):
            cells.setdefault((c["arm"], c["qid"]), []).append(c)
    lines = ["| arm | " + " | ".join(q for _, q in QUESTIONS) + " |", "|---|" + "---|" * len(QUESTIONS)]
    detail = ["| arm | question | passes | wrong | empty | error | answers | prompt tokens/call (median) | calls | seconds (median answer; chain total) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, label in ARMS:
        row = []
        for _, qid in QUESTIONS:
            rs = sorted(cells.get((arm, qid), []), key=lambda c: c["repeat"])
            if not rs:
                row.append("not run")
                continue
            ok = sum(c["correct"] for c in rs)
            row.append(f"{ok}/{len(rs)}")
            wrong = sum(c["outcome"] == "fail" for c in rs)
            empty = sum(c["outcome"] == "empty" for c in rs)
            err = sum(c["outcome"] == "error" for c in rs)
            import re
            answers = ", ".join(
                (re.findall(r"\*\*([^*]+)\*\*", c.get("text", "")) or re.findall(r"-?\d[\d,]*", c.get("text", "")) or ["-"])[-1 if not re.findall(r"\*\*([^*]+)\*\*", c.get("text", "")) else 0][:20]
                if c.get("text") else "error" for c in rs)
            if arm == "rolling64":
                steps = [len(c.get("chain_steps", [])) for c in rs]
                chain_secs = [sum(s.get("seconds") or 0 for s in c.get("chain_steps", [])) for c in rs]
                calls = f"{'/'.join(map(str, steps))} summary steps + 1 answer"
                secs = f"{med([c.get('seconds') for c in rs])}; chain {med(chain_secs)}"
            else:
                calls, secs = "1", med([c.get("seconds") for c in rs])
            detail.append(f"| {label} | {qid} | {ok}/{len(rs)} | {wrong} | {empty} | {err} | {answers} (expect {rs[0]['expect']}) | {med([c.get('prompt_tokens') for c in rs])} | {calls} | {secs} |")
        lines.append(f"| {label} | " + " | ".join(row) + " |")
    out = ["## Passes over repeats", "", *lines, "", "## Detail", "", *detail, "", "## Rolling summary chain steps (tokens per step, API counts)", ""]
    out += ["| history | repeat | step | prompt tokens | completion tokens | finish | seconds |", "|---|---|---|---|---|---|---|"]
    for name in ("p6", "p8r", "real"):
        seen = set()
        for c in sorted(json.loads((ROOT / name / "results.json").read_text()), key=lambda c: (c["repeat"], c["qid"])):
            if c["arm"] != "rolling64":
                continue
            if c["repeat"] in seen:
                continue
            seen.add(c["repeat"])
            for s in c.get("chain_steps", []):
                out.append(f"| {name} | {c['repeat']} | {s['step']} | {s.get('prompt_tokens')} | {s.get('completion_tokens')} | {s.get('finish_reason')} | {s.get('seconds')} |")
    print("\n".join(out))


main()
