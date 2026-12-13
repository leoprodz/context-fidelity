"""Scenario data model: a long agent history with planted constraints."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Turn:
    id: str
    role: Role
    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class Constraint:
    id: str
    turn_id: str
    text: str


@dataclass
class Scenario:
    id: str
    family: str
    source: dict
    turns: list[Turn]
    constraints: list[Constraint]

    def turn_by_id(self, turn_id: str) -> Turn:
        for turn in self.turns:
            if turn.id == turn_id:
                return turn
        raise KeyError(turn_id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "family": self.family,
            "source": self.source,
            "turns": [
                {"id": t.id, "role": t.role, "text": t.text, "meta": t.meta}
                for t in self.turns
            ],
            "constraints": [
                {"id": c.id, "turn_id": c.turn_id, "text": c.text}
                for c in self.constraints
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Scenario":
        return cls(
            id=data["id"],
            family=data["family"],
            source=data["source"],
            turns=[Turn(**t) for t in data["turns"]],
            constraints=[Constraint(**c) for c in data["constraints"]],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Scenario":
        return cls.from_dict(json.loads(path.read_text()))


def render_turn(turn: Turn) -> str:
    """The exact text a model would see for this turn in the history."""
    meta = f" {json.dumps(turn.meta, ensure_ascii=False)}" if turn.meta else ""
    return f"[{turn.id}] {turn.role}{meta}:\n{turn.text}\n"
