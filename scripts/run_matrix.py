#!/usr/bin/env python3
"""Run the final measurement matrix with at most 4 parallel processes.

Per probe: arm A, arms B and C at 64K, arms B and C at 128K (n repeats each) and arm D
once. Probes p6, p8, p9, p10 run on scenario repo-001; p6r and p8r on repo-001r.
Each job is one `scripts/run_experiment.py` process, which checks first that Savant is
still free. Jobs whose output already has all its records are skipped, so it resumes.

usage: python3 scripts/run_matrix.py [--repeats 3] [--workers 4] [--dry-run] [--only p6r,p8r]
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cft.api import savant_is_free

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "final"
GROUPS = {  # job name -> (arms, window, repeats multiplier)
    "A": ("A", None, 1),
    "BC64": ("B,C", 65_536, 1),
    "BC128": ("B,C", 131_072, 1),
    "D": ("D", None, 0),  # one repeat
}
PLAN = [  # (scenario dir, probes file, probe ids)
    ("scenarios/repo-001", "probes.json", ["p6"]),
    ("scenarios/repo-001", "probes-extra.json", ["p8", "p9", "p10"]),
    ("scenarios/repo-001r", "probes.json", ["p6r", "p8r"]),
]


def jobs(repeats: int, only: set[str]):
    for scenario, probes_file, ids in PLAN:
        for probe in ids:
            if only and probe not in only:
                continue
            for group, (arms, window, mult) in GROUPS.items():
                n = repeats * mult if mult else 1
                args = [
                    "--scenario", f"{scenario}/scenario.json",
                    "--probes", f"{scenario}/{probes_file}",
                    "--probe-ids", probe,
                    "--arms", arms,
                    "--repeats", str(n),
                ]  # fmt: skip
                if window:
                    args += ["--window", str(window)]
                yield f"{probe}-{group}", args, len(arms.split(",")) * n


def complete(out: Path, expected: int) -> bool:
    try:
        records = json.loads((out / "results.json").read_text())
    except (OSError, ValueError):
        return False
    return len(records) == expected and all("error" not in r for r in records)


def run_job(name: str, args: list[str], expected: int) -> tuple[str, int]:
    out = OUT / name
    if complete(out, expected):
        return name, 0
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ROOT / "scripts" / "with_key.sh"), sys.executable,
        str(ROOT / "scripts" / "run_experiment.py"), *args, "--out", str(out),
    ]  # fmt: skip
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    with (OUT / f"{name}.log").open("w") as log:
        code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return name, code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3, help="at most 4 (org limit is 10)")
    parser.add_argument("--only", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers > 4:
        parser.error("at most 4 parallel processes")
    plan = list(jobs(args.repeats, {p for p in args.only.split(",") if p}))
    if args.dry_run:
        for name, job_args, expected in plan:
            print(name, expected, "calls:", " ".join(job_args))
        return 0
    if not savant_is_free():
        print("STOP: Savant is no longer listed as free.", file=sys.stderr)
        return 3
    OUT.mkdir(parents=True, exist_ok=True)
    failed = []
    with ThreadPoolExecutor(args.workers) as pool:
        for name, code in pool.map(lambda j: run_job(*j), plan):
            print(f"{name}: {'ok' if code == 0 else f'exit {code}'}", flush=True)
            if code:
                failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
