#!/usr/bin/env python3
"""Aggregate results/behavior/runs.jsonl into results/behavior/summary.json and summary.md. No model calls.

A case counts as solved by an arm when the checker passes in at least 2 of 3 repetitions. Two readings are
published: among completed answers only (timeouts, errors and empty replies set aside), and operational success
(every scheduled repetition counts, so a timeout is a miss). A timeout is not memory loss.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "behavior"
ARMS = ("A", "B", "C")
NAMES = {"A": "whole history", "B": "real compaction summary + later turns", "C": "small-context rival (64K per call)"}


def load():
    last = {}
    for line in (OUT / "runs.jsonl").read_text().splitlines():
        r = json.loads(line)
        last[(r["arm"], r["case"], r["rep"])] = r  # a later record (a retry) replaces an earlier one
    return last


def summarise() -> dict:
    manifest = json.loads((HERE / "manifest.json").read_text())
    runs = load()
    table = {}
    for c in manifest["cases"]:
        row = {}
        for arm in ARMS:
            rs = [runs[(arm, c["id"], i)] for i in range(3) if (arm, c["id"], i) in runs]
            done = [r for r in rs if r["status"] == "ok"]
            passed = sum(bool(r.get("passed")) for r in done)
            row[arm] = {
                "scheduled": 3, "ran": len(rs), "completed": len(done), "passed": passed,
                "timeouts": sum(r["status"] == "timeout" for r in rs), "errors": sum(r["status"] == "error" for r in rs),
                "empty": sum(r["status"] == "no_answer" for r in rs),
                "solved_completed": passed >= 2, "solved_operational": passed >= 2,
                "tokens_in": sum(r.get("tokens_in") or 0 for r in rs), "calls": sum(r.get("calls") or 0 for r in rs),
                "seconds": round(sum(r.get("wall_seconds") or 0 for r in rs), 1),
            }
        table[c["id"]] = row
    solved = {a: sum(table[c][a]["solved_operational"] for c in table) for a in ARMS}
    beats = sorted(c for c in table if table[c]["A"]["solved_operational"] and not table[c]["C"]["solved_operational"])
    rival_wins = sorted(c for c in table if table[c]["C"]["solved_operational"] and not table[c]["A"]["solved_operational"])
    a_not_b = sorted(c for c in table if table[c]["A"]["solved_operational"] and not table[c]["B"]["solved_operational"])
    ledger = OUT / "ledger-chain.json"
    prep = json.loads(ledger.read_text())["calls"] if ledger.exists() else []
    return {"cases": table, "cases_solved": solved, "A_beats_C": beats, "C_beats_A": rival_wins, "A_pass_B_fail": a_not_b,
            "rival_preparation": {"calls": len(prep), "tokens_in": sum(p["tokens_in"] or 0 for p in prep),
                                  "seconds": round(sum(p["seconds"] for p in prep), 1)},
            "separated_fragment_cases": [c["id"] for c in manifest["cases"] if c["separated_fragments"]]}


def markdown(s: dict) -> str:
    lines = ["| Case | " + " | ".join(NAMES[a] for a in ARMS) + " |", "|---|---|---|---|"]
    for cid, row in s["cases"].items():
        cells = []
        for a in ARMS:
            r = row[a]
            infra = r["timeouts"] + r["errors"] + r["empty"] + (3 - r["ran"])
            cells.append(f"{r['passed']}/{r['completed']} passed" + (f", {infra} not completed" if infra else ""))
        lines.append(f"| {cid} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Cases solved (checker passes in 2 of 3 repetitions): " + ", ".join(f"{a} {s['cases_solved'][a]}/8" for a in ARMS))
    runs = {a: sum(r[a]["passed"] for r in s["cases"].values()) for a in ARMS}
    done = {a: sum(r[a]["completed"] for r in s["cases"].values()) for a in ARMS}
    lines.append("Runs passed (of completed): " + ", ".join(f"{a} {runs[a]}/{done[a]}" for a in ARMS))
    lines.append(f"A solves and C does not: {s['A_beats_C'] or 'none'}. C solves and A does not: {s['C_beats_A'] or 'none'}. "
                 f"A solves and B does not: {s['A_pass_B_fail'] or 'none'}.")
    return "\n".join(lines)


if __name__ == "__main__":
    s = summarise()
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    (OUT / "summary.md").write_text(markdown(s) + "\n")
    print(markdown(s))
