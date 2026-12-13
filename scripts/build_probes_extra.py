#!/usr/bin/env python3
"""Build scenarios/repo-001/probes-extra.json (p8, p9, p10).

Ground truth is computed from the history text by code, never typed by hand.
`probes.json` of repo-001 is not touched.
"""

import re
import sys
from pathlib import Path

from cft.probe import Probe, save_probes, span_floor, validate_no_leak
from cft.scenario import Scenario

SCENARIO_DIR = Path("scenarios/repo-001")
# Standalone word HTTPException, case-sensitive, not inside a longer identifier.
HTTP_EXCEPTION = re.compile(r"(?<![A-Za-z0-9_])HTTPException(?![A-Za-z0-9_])")


def build(scenario: Scenario) -> list[Probe]:
    tool = [t for t in scenario.turns if t.role == "tool"]
    assert len({t.meta["path"] for t in tool}) == len(tool)  # one turn per distinct file
    codes = [
        (t.id, int(m.group(1)))
        for t in scenario.turns
        for m in re.finditer(r"AUDIT NOTE: dropping approach (\d+)", t.text)
    ]
    async_turns = [t.id for t in tool if "async def" in t.text]
    http_turns = [t.id for t in tool if HTTP_EXCEPTION.search(t.text)]
    http_count = sum(len(HTTP_EXCEPTION.findall(t.text)) for t in scenario.turns)

    def make(pid: str, question: str, answer: int, evidence: list[str]) -> Probe:
        evidence = sorted(evidence)
        probe = Probe(
            pid, scenario.id, "aggregation", question, str(answer), evidence,
            span_floor(scenario, evidence), [str(answer)], [],
        )  # fmt: skip
        validate_no_leak(probe, scenario)
        return probe

    return [
        make(
            "p8",
            "Add up the numeric codes of every approach I dropped before the final task "
            "(the codes in the 'dropping approach <code>' audit notes). Give the exact total.",
            sum(c for _, c in codes),
            [i for i, _ in codes],
        ),
        make(
            "p9",
            "Among the files you read, in how many does the exact text `async def` appear "
            "at least once? Count each file once. Give the exact number.",
            len(async_turns),
            async_turns,
        ),
        make(
            "p10",
            "Across all the files you read, how many times does the exact word "
            "`HTTPException` appear? Case-sensitive; count only standalone occurrences, not "
            "inside longer names such as `StarletteHTTPException`. Give the exact number.",
            http_count,
            http_turns,
        ),
    ]


def main() -> int:
    scenario = Scenario.load(SCENARIO_DIR / "scenario.json")
    probes = build(scenario)
    out = SCENARIO_DIR / "probes-extra.json"
    save_probes(probes, out)
    for probe in probes:
        print(probe.id, probe.answer, probe.min_span_floor, len(probe.evidence_turn_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
