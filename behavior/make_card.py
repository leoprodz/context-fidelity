#!/usr/bin/env python3
"""Render the result card (static HTML) from the saved results. No model calls, no live data.
usage: make_card.py <out.html>
"""

import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
out = Path(sys.argv[1])
s = json.loads((ROOT / "results/behavior/summary.json").read_text())
m = json.loads((HERE / "manifest.json").read_text())
turns = [json.loads(x) for x in (ROOT / m["source_history"]).read_text().splitlines()]
q1 = next(x for x in re.split(r"(?<=[.])\s", turns[0]["content"]) if "route decorator" in x)
q2 = next(x.strip("- ") for x in turns[m["summary_turn"] - 1]["content"].splitlines() if "on_event" in x)
cols = (("A", "Whole history"), ("B", "Real compaction summary + later turns"), ("C", "Small-context rival (64K per call)"))
case1 = m["cases"][0]
rows = ""
for cid, row in s["cases"].items():
    cells = "".join(f'<td class="{"ok" if row[a]["passed"] == row[a]["completed"] else "bad"}">{row[a]["passed"]}/{row[a]["completed"]}</td>'
                    for a, _ in cols)
    f = next(c["file"] for c in m["cases"] if c["id"] == cid)
    rows += f"<tr><th>{cid} <span>{html.escape(f)}</span></th>{cells}</tr>"
tot = {a: sum(r[a]["passed"] for r in s["cases"].values()) for a, _ in cols}
done = {a: sum(r[a]["completed"] for r in s["cases"].values()) for a, _ in cols}
runs = sum(r[a]["ran"] for r in s["cases"].values() for a, _ in cols)
solved = ", ".join(f'{n.split(" (")[0].lower()} {s["cases_solved"][a]} of 8' for a, n in cols)
page = f"""<!doctype html><meta charset="utf-8"><title>Context Fidelity Test: result card</title>
<style>body{{margin:0;background:#0d1516;color:#fff;font:16px/1.4 -apple-system,Helvetica,Arial,sans-serif;padding:36px}}
h1{{font-size:34px;margin:0 0 6px}}p{{margin:6px 0;color:#c9d6d6}}table{{border-collapse:collapse;margin:18px 0;width:100%}}
th,td{{border-bottom:1px solid #2c4446;padding:8px 10px;text-align:center}}th:first-child{{text-align:left}}
th span{{font:12px Menlo,monospace;color:#8aa}}td{{font:700 20px Menlo,monospace}}.ok{{color:#acffbc}}.bad{{color:#ff8a7a}}
.verdict{{font-size:22px;font-weight:700;color:#acffbc;margin:14px 0}}blockquote{{margin:8px 0;padding:8px 14px;border-left:3px solid #69c9c8;color:#e6f0f0}}
small{{color:#8aa}}</style>
<h1>Did the compaction change what the agent does?</h1>
<p>Task: continue a real audit of the public FastAPI repository after Claude Code compacted the session (1,448 turns). Eight frozen cases, three runs each, scored by code.</p>
<table><tr><th>Case</th>{"".join(f"<th>{n}</th>" for _, n in cols)}</tr>{rows}
<tr><th>Runs passed</th>{"".join(f"<td>{tot[a]}/{done[a]}</td>" for a, _ in cols)}</tr></table>
<div class="verdict">No regression found. The long-context advantage was not shown against a competent external memory.</div>
<p>Cases solved (checker passes in 2 of 3 runs): {solved}. Repair test: not run, because no case passed with the whole history and failed after compaction.</p>
<p>What the tasks rest on, case {case1["id"]} (turn ids from the session):</p>
<blockquote>[t0001] {html.escape(q1)}</blockquote><blockquote>[t{m["summary_turn"]:04d}] {html.escape(q2)}</blockquote>
<small>{runs} runs. Rival: notes built in {s["rival_preparation"]["calls"]} calls plus 3 calls per run. Values come from results/behavior/summary.json and behavior/manifest.json. One session, mechanical tasks, our own rival.</small>"""
out.write_text(page)
print("wrote", out)
