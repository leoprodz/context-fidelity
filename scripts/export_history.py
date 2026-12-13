#!/usr/bin/env python3
"""Export a scenario as a `diagnose` history (JSONL, one {role, content} per turn)
plus the question and expected answer of one of its probes.

usage: python3 scripts/export_history.py scenarios/repo-001r p6r results/diagnose-example/p6r
writes <out>.jsonl and prints the `diagnose` flags for the probe.
"""

import json
import shlex
import sys
from pathlib import Path

from cft.probe import load_probes
from cft.scenario import Scenario


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    scenario_dir, probe_id, out = Path(argv[1]), argv[2], Path(argv[3])
    scenario = Scenario.load(scenario_dir / "scenario.json")
    probes = {}
    for name in ("probes.json", "probes-extra.json"):
        if (scenario_dir / name).exists():
            probes.update({p.id: p for p in load_probes(scenario_dir / name)})
    if probe_id not in probes:
        print(f"unknown probe {probe_id}; have {sorted(probes)}", file=sys.stderr)
        return 2
    path = out.with_suffix(".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for turn in scenario.turns:
            handle.write(json.dumps({"role": turn.role, "content": turn.text}) + "\n")
    probe = probes[probe_id]
    print(
        f"--history {shlex.quote(str(path))} --question {shlex.quote(probe.question)} "
        f"--expect {shlex.quote(probe.answer)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
