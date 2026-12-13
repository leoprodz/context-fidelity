#!/usr/bin/env python3
"""Build the pinpoint case for `locate`: the bundled repo-001 history with ONE extra early
user turn that states a house rule. Scenario files are not edited; the copy goes to <out>.jsonl.

usage: python3 scripts/make_locate_case.py results/locate-example/pinpoint-history
prints the `cft locate` flags for the case.
"""

import json
import shlex
import sys
from pathlib import Path

from cft.scenario import Scenario

RULE = (
    "Style item for this audit and every change after it: any callable exposed outside "
    "its module is capped at 11 inputs. Report anything above that."
)
QUESTION = "What is the maximum number of parameters a public function may take in this project?"
REGEX = r"\b11\b"  # does not match a citation such as [t0011], unlike a bare number match
INSERT_AFTER = 2  # after the opening user turn and the agent's plan


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[1]).with_suffix(".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    turns = [{"role": t.role, "content": t.text} for t in Scenario.load(Path("scenarios/repo-001/scenario.json")).turns]
    turns.insert(INSERT_AFTER, {"role": "user", "content": RULE})
    path.write_text("".join(json.dumps(t) + "\n" for t in turns))
    print(f"--history {shlex.quote(str(path))} --question {shlex.quote(QUESTION)} "
          f"--expect-regex {shlex.quote(REGEX)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
