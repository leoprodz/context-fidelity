#!/usr/bin/env python3
"""Run the context arms over a scenario's probes against the SubQ API.

Arms: A full history, B compaction, C BM25 retrieval, D Snap gate (retrieval, or the
full history when the gate is not confident). Every call is recorded with its outcome:
pass, wrong, or "empty: output budget" (the model spent its output budget on reasoning
and wrote no answer). Retries on HTTP 429 and 5xx are built into `cft.api`.
Run it through `scripts/with_key.sh` so the key never appears on a command line.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from cft.api import DEFAULT_MAX_TOKENS, SAVANT, SNAP, chat, decide, savant_is_free
from cft.arms import compact_arm, full_arm, rag_arm
from cft.evaluate import OUTCOME_LABELS, classify, evaluate
from cft.probe import load_probes
from cft.scenario import Scenario
from cft.summary import make_summarizer

JUDGE_MAX_TOKENS = 1500


def build_messages(arm, scenario, probe, summarize, window):
    if arm == "A":
        return full_arm(scenario, probe)
    if arm == "B":
        return compact_arm(scenario, probe, summarize, budget=window)
    return rag_arm(scenario, probe, budget=window)


def gate_route(scenario, probe, threshold):
    """Arm D: ask Snap whether the retrieved fragments can answer exactly."""
    rag_messages = rag_arm(scenario, probe)
    decision = decide(
        SNAP,
        rag_messages[-1]["content"],
        {
            probe.id: {
                "type": "noul",
                "instructions": (
                    "Can this be answered EXACTLY from the retrieved "
                    f"fragments? Question: {probe.question}"
                ),
                "criteria": {
                    "true": "the exact answer is in the fragments",
                    "false": "information is missing",
                },
            }
        },
    )
    probability = decision["answers"].get(probe.id, {}).get("noul", 0.0)
    route = "rag" if probability >= threshold else "full"
    messages = rag_messages if route == "rag" else full_arm(scenario, probe)
    gate = {"gate_noul": probability, "gate_route": route, "gate_seconds": decision["seconds"]}
    return messages, gate


def run_one(arm, scenario, probe, summarize, args):
    gate = {}
    if arm == "D":
        messages, gate = gate_route(scenario, probe, args.gate_threshold)
    else:
        messages = build_messages(arm, scenario, probe, summarize, args.window)
    response = chat(SAVANT, messages, max_tokens=args.max_tokens)
    verdict = evaluate(
        probe,
        response["text"],
        lambda m: chat(SAVANT, m, max_tokens=JUDGE_MAX_TOKENS)["text"],
    )
    outcome = classify(verdict["correct"], response["text"], response.get("finish_reason"))
    return {
        "scenario": scenario.id,
        "probe": probe.id,
        "kind": probe.kind,
        "span_floor": probe.min_span_floor,
        "arm": arm,
        "window": args.window if arm in ("B", "C") else None,
        "max_tokens": args.max_tokens,
        "answer": response["text"],
        "finish_reason": response.get("finish_reason"),
        "usage": response["usage"],
        "seconds": response["seconds"],
        "outcome": outcome,
        **gate,
        **verdict,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", type=Path, default=Path("scenarios/repo-001/scenario.json"))
    parser.add_argument("--probes", type=Path, default=Path("scenarios/repo-001/probes.json"))
    parser.add_argument("--arms", default="A,B,C")
    parser.add_argument("--probe-ids", default="")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--gate-threshold", type=float, default=0.9)
    parser.add_argument("--window", type=int, default=65_536)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="output budget per answer, reasoning included (default %(default)s)",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--skip-pricing-check",
        action="store_true",
        help="do not check that Savant is still listed as free before calling it",
    )
    args = parser.parse_args(argv)

    if not args.skip_pricing_check and not savant_is_free():
        print(
            "STOP: Savant is no longer listed as free (or the page is unreachable).",
            file=sys.stderr,
        )
        return 3

    scenario = Scenario.load(args.scenario)
    probes = load_probes(args.probes)
    if args.probe_ids:
        wanted = set(args.probe_ids.split(","))
        probes = [p for p in probes if p.id in wanted]
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out or Path("results") / f"{scenario.id}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summarize = make_summarizer(chat, SAVANT, args.max_tokens)
    records = []
    for probe in probes:
        for arm in arms:
            for repeat in range(1, args.repeats + 1):
                label = f"{probe.id}/{arm}/r{repeat}"
                try:
                    record = run_one(arm, scenario, probe, summarize, args)
                    record["repeat"] = repeat
                    print(
                        f"{label}: {OUTCOME_LABELS[record['outcome']]} "
                        f"{record['seconds']}s",
                        flush=True,
                    )
                except Exception as error:  # noqa: BLE001 - keep the run alive on one bad call
                    record = {
                        "scenario": scenario.id,
                        "probe": probe.id,
                        "arm": arm,
                        "repeat": repeat,
                        "error": str(error),
                    }
                    print(f"{label}: ERROR {error}", flush=True)
                records.append(record)
                (out_dir / "results.json").write_text(
                    json.dumps(records, ensure_ascii=False, indent=1)
                )

    (out_dir / "RESULTS.md").write_text(render_markdown(records))
    print(f"wrote {out_dir}")
    return 0


def render_markdown(records: list[dict]) -> str:
    """One line per probe and arm: passes over repeats, and how many were empty."""
    lines = [
        "| probe | arm | window | passes | wrong | empty: output budget | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    keys = sorted({(r["probe"], r["arm"]) for r in records})
    for probe, arm in keys:
        rows = [r for r in records if r["probe"] == probe and r["arm"] == arm]
        ok = [r for r in rows if "error" not in r]

        def count(name):
            return sum(r["outcome"] == name for r in ok)

        window = next((f"{r['window']:,}" for r in ok if r.get("window")), "-")
        lines.append(
            f"| {probe} | {arm} | {window} | {count('pass')}/{len(rows)} | {count('fail')} "
            f"| {count('empty')} | {len(rows) - len(ok)} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
