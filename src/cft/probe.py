"""Probes: questions whose evidence lives far apart in the history.

A probe is only a context probe if its minimal evidence span cannot fit in
the rival window. The span is measured on the serialized history with
`token_floor`, a conservative lower bound.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .scenario import Scenario, render_turn
from .tokens import token_floor

KINDS = ("constraint", "contradiction", "provenance", "aggregation")


@dataclass
class Probe:
    id: str
    scenario_id: str
    kind: str
    question: str
    answer: str
    evidence_turn_ids: list[str]
    min_span_floor: int = 0
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "scenario_id": self.scenario_id,
            "kind": self.kind,
            "question": self.question,
            "answer": self.answer,
            "evidence_turn_ids": self.evidence_turn_ids,
            "min_span_floor": self.min_span_floor,
            "must_contain": self.must_contain,
            "must_not_contain": self.must_not_contain,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Probe":
        return cls(**data)


def turn_offsets(scenario: Scenario) -> dict[str, tuple[int, int]]:
    """(start, end) token-floor offsets of every turn in the history."""
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for turn in scenario.turns:
        size = token_floor(render_turn(turn))
        offsets[turn.id] = (cursor, cursor + size)
        cursor += size
    return offsets


def span_floor(scenario: Scenario, evidence_turn_ids: list[str]) -> int:
    """Distance between the farthest-apart evidence pieces.

    Includes everything between them, so it is the minimum amount of
    history a model must hold at once to answer the probe.
    """
    offsets = turn_offsets(scenario)
    pieces = [offsets[tid] for tid in evidence_turn_ids]
    start = min(s for s, _ in pieces)
    end = max(e for _, e in pieces)
    return end - start


def validate_no_leak(probe: Probe, scenario: Scenario) -> None:
    """The question must not contain its own answer."""
    answer = probe.answer.strip().lower()
    if answer and answer in probe.question.lower():
        raise ValueError(f"{probe.id}: question leaks the answer")

    for tid in probe.evidence_turn_ids:
        scenario.turn_by_id(tid)  # raises KeyError if unknown


def save_probes(probes: list[Probe], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([p.to_dict() for p in probes], ensure_ascii=False, indent=1))


def load_probes(path: Path) -> list[Probe]:
    return [Probe.from_dict(d) for d in json.loads(path.read_text())]
