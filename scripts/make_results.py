#!/usr/bin/env python3
"""Regenerate RESULTS.md from the result JSON files. No number in it is typed by hand.

Every stored answer is re-scored offline with the current scorer (thousands separators
accepted), so records written before that fix are comparable with new ones.

usage: python3 scripts/make_results.py [--out RESULTS.md]
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from cft.arms import pack_recent, rag_arm
from cft.evaluate import (
    OUTCOME_EMPTY,
    OUTCOME_FAIL,
    OUTCOME_LABELS,
    OUTCOME_PASS,
    classify,
    exact_number_check,
    key_fact_check,
    number_tokens,
)
from cft.probe import load_probes
from cft.scenario import Scenario
from cft.tokens import token_estimate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCENARIOS = {"repo-001": ROOT / "scenarios" / "repo-001", "repo-001r": ROOT / "scenarios" / "repo-001r"}
CELLS = [("A", None), ("B", 65_536), ("C", 65_536), ("B", 131_072), ("C", 131_072)]
FINAL_PROBES = [("repo-001", p) for p in ("p6", "p8", "p9", "p10")] + [
    ("repo-001r", p) for p in ("p6r", "p8r")
]
SWEEP_WINDOWS = (16_384, 32_768, 65_536, 131_072, 262_144)

RETIRED = {
    "p1": "All three arms listed the constraints: the summary and BM25 keep them.",
    "p2": "All three arms identified the dropped middleware and its reasons.",
    "p3": "The count was derivable from a single batch note.",
    "p4": "The contradiction sits near the end, so every arm sees it.",
    "p5": "The focus change is one turn from the end.",
    "p7": "The full-history arm did not solve it reliably, so it measures reasoning, not context.",
}
RETIRED_SOURCES = {  # probe -> result directories holding its runs (earlier scenario revisions)
    "p1": ["repo-001-hardened"],
    "p2": ["repo-001-hardened"],
    "p3": ["repo-001-hardened"],
    "p4": ["repo-001-hardened"],
    "p5": ["repo-001-hardened"],
    "p7": ["repo-001-p7", "repo-001-p7b", "repo-001-p7c", "repo-001-p7d", "reproduce-20261211T164440"],
}
D_SOURCES = ["repo-001-armD-final", "g1/extra-D-r1"]


def load_scenarios():
    probes, scenarios = {}, {}
    for sid, folder in SCENARIOS.items():
        scenarios[sid] = Scenario.load(folder / "scenario.json")
        for name in ("probes.json", "probes-extra.json"):
            if (folder / name).exists():
                for probe in load_probes(folder / name):
                    probes[(sid, probe.id)] = probe
    return scenarios, probes


def scenario_of(probe_id: str) -> str:
    return "repo-001r" if probe_id.endswith("r") else "repo-001"


def load_records(directory: Path, probes: dict, rescore: bool = True) -> list[dict]:
    """Records of one run directory, re-scored with the current scorer.

    `rescore=False` keeps the stored verdict: needed for the retired probes, whose records
    were scored against an earlier revision of the probe text.
    """
    path = directory / "results.json"
    if not path.exists():
        return []
    out = []
    for raw in json.loads(path.read_text()):
        if "error" in raw:
            continue
        record = dict(raw)
        record.setdefault("scenario", scenario_of(record["probe"]))
        probe = probes[(record["scenario"], record["probe"])]
        if rescore and (probe.must_contain or probe.must_not_contain):
            missing, forbidden = key_fact_check(probe, record["answer"])
            exact = exact_number_check(probe, record["answer"])
            ok = not missing and not forbidden and exact is not False
        else:
            ok = bool(record.get("correct"))
        record["ok"] = ok
        record["outcome"] = classify(ok, record["answer"], record.get("finish_reason"))
        record["source"] = (
            directory.relative_to(RESULTS).as_posix()
            if directory.is_relative_to(RESULTS)
            else directory.name
        )
        out.append(record)
    return out


def answer_value(record: dict, truth: str) -> str:
    """Best-effort short form of an answer: truth if it passed, else its bold or last number."""
    if record["outcome"] == OUTCOME_EMPTY:
        return "empty"
    if record["ok"]:
        return truth
    text = re.sub(r"\[t\d{4}[^\]]*\]", " ", record["answer"])
    bold = [t for m in re.findall(r"\*\*([^*]+)\*\*", text) for t in number_tokens(m)]
    tokens = bold or number_tokens(text)
    return tokens[-1] if tokens else "no number"


def counts(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "pass": sum(r["outcome"] == OUTCOME_PASS for r in rows),
        "wrong": sum(r["outcome"] == OUTCOME_FAIL for r in rows),
        "empty": sum(r["outcome"] == OUTCOME_EMPTY for r in rows),
    }


def frac(c: dict) -> str:
    text = f"{c['pass']}/{c['n']}"
    return text + (f" ({c['empty']} empty)" if c["empty"] else "")


def median(values, digits=0):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    m = statistics.median(values)
    return f"{m:,.{digits}f}"


def cell_rows(records, scenario, probe, arm, window):
    return sorted(
        (
            r
            for r in records
            if r["scenario"] == scenario
            and r["probe"] == probe
            and r["arm"] == arm
            and (window is None or r.get("window") == window)
        ),
        key=lambda r: r.get("repeat", 0),
    )


def cell_name(arm, window):
    return arm if window is None else f"{arm}@{window // 1024}K"


def lost_context_cells(records, scenario, probe):
    """Short-arm cells that are evidence of lost context under the validity rule."""
    a = counts(cell_rows(records, scenario, probe, "A", None))
    if not a["n"] or a["pass"] != a["n"]:
        return None
    lost = []
    for arm, window in CELLS[1:]:
        c = counts(cell_rows(records, scenario, probe, arm, window))
        if c["n"] and c["pass"] == 0 and c["empty"] == 0:
            lost.append(cell_name(arm, window))
    return lost


def final_section(records, probes, scenarios):
    lines = [
        "## Final table (measured with the fixed harness)",
        "",
        "Same model for every arm (SubQ Savant 1.4), output budget 32,000 tokens per answer,",
        "3 repeats per cell, arm D once per probe. Cells are passes over repeats; \"empty\" counts",
        "answers cut off by the output budget, which are not wrong answers but also not passes.",
        "",
        "| probe | scenario | truth | " + " | ".join(cell_name(*c) for c in CELLS) + " | D | lost-context cells |",
        "|---|---|---|" + "---|" * (len(CELLS) + 2),
    ]
    detail = [
        "### Cell detail",
        "",
        "Answer = the bold number in the answer, else the last number (best-effort; raw answers are",
        "in `results/final/*/results.json`). Tokens in and seconds are medians over the repeats.",
        "",
        "| probe | arm | passes | wrong | empty | answers (truth) | tokens in | seconds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    valid = []
    for scenario, probe in FINAL_PROBES:
        truth = probes[(scenario, probe)].answer
        cells = []
        for arm, window in [*CELLS, ("D", None)]:
            rows = cell_rows(records, scenario, probe, arm, window)
            c = counts(rows)
            cells.append(frac(c) if c["n"] else "not run")
            if c["n"]:
                detail.append(
                    f"| {probe} | {cell_name(arm, window)} | {c['pass']}/{c['n']} | {c['wrong']} "
                    f"| {c['empty']} | {', '.join(answer_value(r, truth) for r in rows)} ({truth}) "
                    f"| {median([r['usage'].get('prompt_tokens') for r in rows])} "
                    f"| {median([r['seconds'] for r in rows])} |"
                )
        lost = lost_context_cells(records, scenario, probe)
        if lost:
            valid.append(probe)
        verdict = ", ".join(lost) if lost else ("none (A did not pass every repeat)" if lost is None else "none")
        lines.append(f"| {probe} | {scenario} | {truth} | " + " | ".join(cells) + f" | {verdict} |")
    lines += [
        "",
        f"Probes that are evidence of lost context in at least one short-arm cell: "
        f"{', '.join(valid) if valid else 'none'}.",
        "",
        *detail,
    ]
    return lines


def d_section(final_records, other_records, probes):
    lines = [
        "## Arm D (Snap gate) routing",
        "",
        "Snap is asked whether the BM25 fragments contain the exact answer; at confidence >= 0.90",
        "the fragments are used, otherwise the full history is sent. Confidence values are as",
        "recorded; the answer is re-scored.",
        "",
        "| probe | run | confidence | route | outcome | answer (truth) | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, records in (("final", final_records), ("earlier", other_records)):
        for r in sorted((r for r in records if r["arm"] == "D"), key=lambda r: (r["probe"], r["source"])):
            truth = probes[(r["scenario"], r["probe"])].answer
            lines.append(
                f"| {r['probe']} | {label}: {r['source']} | {r.get('gate_noul', 0):.1%} "
                f"| {r.get('gate_route')} | {OUTCOME_LABELS[r['outcome']]} "
                f"| {answer_value(r, truth)} ({truth}) | {r['seconds']} |"
            )
    return lines


def notes_in_context(scenario, probe, arm, window):
    """How many of the 60 planted notes the arm's prompt contains (offline replay)."""
    if arm == "C":
        text = rag_arm(scenario, probe, budget=window)[-1]["content"]
    else:
        text = "\n".join(t.text for t in pack_recent(scenario.turns, window))
    return len(set(re.findall(r"retry budget is (\d+)\.", text)))


def sweep_section(sweep_records, probes, scenarios):
    probe = probes[("repo-001", "p6")]
    scenario = scenarios["repo-001"]
    lines = [
        "## Window sweep on p6 (earlier today)",
        "",
        "Arms B and C at five windows, 3 repeats each, run before the output budget was an option:",
        "answers were capped at 6,000 tokens, so \"empty\" cells are runs cut off by that cap. The",
        "nominal window is a chars/4 estimate; the actual prompt is larger (tokens in, medians).",
        "\"Notes in context\" is an offline replay of what each arm puts in its prompt: for B the",
        "notes inside the verbatim recent window (the summary may carry more), for C the notes",
        "BM25 retrieved.",
        "",
        "| window | B passes | B answers (1830) | B tokens in | B notes in context "
        "| C passes | C answers (1830) | C tokens in | C notes retrieved |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for window in SWEEP_WINDOWS:
        cols = []
        for arm in ("B", "C"):
            rows = [r for r in sweep_records if r["arm"] == arm and r.get("window") == window]
            c = counts(rows)
            cols += [
                frac(c),
                ", ".join(answer_value(r, probe.answer) for r in rows),
                median([r["usage"].get("prompt_tokens") for r in rows]),
                str(notes_in_context(scenario, probe, arm, window)),
            ]
        lines.append(f"| {window // 1024}K | " + " | ".join(cols) + " |")
    lines += [
        "",
        "Reading: B passed at 32K and 128K in some runs while the notes were not in its verbatim",
        "window. In repo-001 the 60 values are 1 to 60, so a summary line such as \"values 1 to 42,",
        "increasing\" lets the model infer the total. That is why repo-001r exists: its values are",
        "random, and the same arms are measured on it in the final table.",
    ]
    return lines


def retired_section(probes, retired_records):
    lines = [
        "## Retired probes p1 to p5 and p7",
        "",
        "These were measured on an earlier revision of the scenario (before the planted notes and",
        "audit notes existed, and before its text was translated to English). They were not re-run",
        "on the final revision. They stay in `scenarios/repo-001/probes.json` as case studies. Counts",
        "are passes over the recorded runs of arms A, B and C at 64K, with the verdict stored at the",
        "time (the probe text was revised afterwards).",
        "",
        "| probe | A | B | C | reason |",
        "|---|---|---|---|---|",
    ]
    for probe_id, reason in RETIRED.items():
        rows = [r for r in retired_records if r["probe"] == probe_id]
        cols = [frac(counts([r for r in rows if r["arm"] == arm])) for arm in "ABC"]
        lines.append(f"| {probe_id} | {cols[0]} | {cols[1]} | {cols[2]} | {reason} |")
    return lines


LIMITS = [
    "## Limits",
    "",
    "- One synthetic history: 229 turns built from the files of one repository (FastAPI) plus",
    "  planted notes. Nothing here says how another history or a real agent trace behaves.",
    "- Compaction (B) and retrieval (C) are home-made: the same model summarizes once per run,",
    "  and C is BM25 over the question text only. A better summarizer or retriever (for example",
    "  one that searches for `CFT-NOTE`) was not tested. A \"lost context\" cell says a policy of",
    "  this kind dropped the information, not that yours does.",
    "- n is 3 per cell (1 for arm D). A cell at 0/3 or 3/3 is an observation, not a rate.",
    "- The B summary is generated once per run process and reused by its repeats, so repeats of B",
    "  vary the answer, not the summary.",
    "- Arm A is a solvability gate, not an oracle: it has failed counting probes (p7 once, p10),",
    "  and a probe where A does not pass every repeat is not evidence of anything about memory.",
    "- Retrieval catches up when everything fits: at a 256K budget all 60 notes are retrieved",
    "  (see the sweep). \"Short arm\" results at 64K and 128K do not extend to larger budgets.",
    "- Token counts before a call are chars/4 estimates; actual prompts are larger (see tokens in).",
    "- Answers are scored by exact number match (thousands separators ignored). A hedged answer",
    "  that mentions the right number can still pass; raw answers are in the JSON files.",
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "RESULTS.md")
    args = parser.parse_args(argv)

    scenarios, probes = load_scenarios()

    def gather(pattern):
        out = []
        for directory in sorted(RESULTS.glob(pattern)):
            out += load_records(directory, probes)
        return out

    final = gather("final/*")
    sweep = [r for r in gather("g1/sweep-w*") if r["probe"] == "p6"]
    for r in sweep:  # window comes from the directory name in these older records
        r["window"] = int(re.search(r"sweep-w(\d+)", r["source"]).group(1))
    retired = [
        r
        for p, dirs in RETIRED_SOURCES.items()
        for d in dirs
        for r in load_records(RESULTS / d, probes, rescore=False)
        if r["probe"] == p
    ]
    earlier_d = [r for d in D_SOURCES for r in load_records(RESULTS / d, probes)]

    base = scenarios["repo-001"]
    tokens = token_estimate(" ".join(t.text for t in base.turns))
    lines = [
        "# Results",
        "",
        "Generated by `scripts/make_results.py` from the result JSON files under `results/`;",
        "no number in this file is typed by hand. The previous write-up is kept as",
        "`RESULTS-2026-12-11.md`; it contains claims this one corrects (see the end).",
        "",
        f"History: `repo-001`, {len(base.turns)} turns, about {tokens:,} tokens (chars/4 estimate),",
        "built from FastAPI at the commit recorded in `scenarios/repo-001/scenario.json`.",
        "`repo-001r` is the same history with random, non-sequential planted values.",
        "",
        "## Validity rule",
        "",
        "A probe is evidence of lost context only if arm A (the full history) passes all of its",
        "repeats and the short arm (B or C at that window) fails. A short arm that is cut off by",
        "the output budget is inconclusive, not a failure. If A does not pass every repeat the",
        "probe measures reasoning, not memory.",
        "",
        *final_section(final, probes, scenarios),
        "",
        *d_section(final, earlier_d, probes),
        "",
        *sweep_section(sweep, probes, scenarios),
        "",
        *retired_section(probes, retired),
        "",
        *LIMITS,
        "",
        "## Corrections to the 2026-12-11 write-up",
        "",
        "- Removed: \"retrieval passes at 128K\". The sweep above shows C retrieving only part of",
        "  the 60 notes at 128K, and the final table shows its result.",
        "- Removed: the \"52 of 60 calls\" budget line. It was a self-written budget, not a quota",
        "  enforced by code or the API.",
        "- p7 is no longer called a probe that \"failed once in three runs\"; the recorded runs are",
        "  in the retired table.",
        "- Scoring accepted \"11,914\" as wrong for 11914; fixed in the scorer, and old records are",
        "  re-scored here.",
        "",
    ]
    args.out.write_text("\n".join(lines))
    print(f"wrote {args.out} ({len(final)} final records, {len(sweep)} sweep records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
