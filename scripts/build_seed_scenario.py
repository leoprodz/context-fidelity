#!/usr/bin/env python3
"""Build the seed repository scenario from a pinned public repository.

Deterministic: same repo commit -> same scenario and probes. The history is a
plausible repo-wide audit session: file reads, assistant notes, one rejected
approach, one requirement change and one contradicting late instruction.
"""

import argparse
import random
import re
import subprocess
from pathlib import Path

from cft.probe import Probe, save_probes, span_floor, validate_no_leak
from cft.scenario import Constraint, Scenario, Turn
from cft.tokens import token_estimate, token_floor

BATCH_MIN = 5
RIVAL_WINDOW = 65_536
RANDOM_SEED = 20261213  # fixed seed of the random-values variant (repo-001r)

CONSTRAINTS = [
    ("c1", "Never change the signature of an existing public function."),
    ("c2", "All new code must be async and must not block the event loop."),
    ("c3", "User-facing error messages stay exactly as they are."),
]


def git_commit(repo: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


TEXT_SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".json", ".txt", ".cfg", ".ini"}
MAX_FILE_BYTES = 300_000


def text_files(repo: Path, max_bytes: int) -> list[Path]:
    """Deterministic, size-capped list of text files in the repo."""
    picked: list[Path] = []
    total = 0
    for path in sorted(p for p in repo.rglob("*") if p.is_file()):
        if ".git" in path.parts or path.suffix not in TEXT_SUFFIXES:
            continue
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            continue
        if total + size > max_bytes:
            break
        picked.append(path)
        total += size
    return picked


def build(
    repo: Path,
    subdir: str,
    scenario_id: str,
    max_bytes: int,
    variant: str = "sequential",
    seed: int = RANDOM_SEED,
) -> tuple[Scenario, list[Probe]]:
    """variant "sequential" is repo-001 (values 1..60, codes an arithmetic series).

    variant "random" is repo-001r: same history, same positions, same counts, but the
    planted values are random non-sequential integers from a fixed seed, so a total
    cannot be inferred from a summary line such as "values 1 to 42".
    """
    files = text_files(repo, max_bytes)
    commit = git_commit(repo)
    batch_size = max(BATCH_MIN, len(files) // 12)
    read_files = [
        path for i, path in enumerate(files) if i < 8 * batch_size or "routing" in str(path)
    ]
    rng = random.Random(seed)
    if variant == "random":
        needle_values = rng.sample(range(2, 100), 60)
    else:
        needle_values = list(range(1, 61))
    needle_at = {
        int(len(read_files) * (i + 0.5) / len(needle_values)): value
        for i, value in enumerate(needle_values)
    }
    ledger_count = 23
    if variant == "random":
        ledger_codes = rng.sample(range(100, 1000), ledger_count)
    else:
        ledger_codes = [(i * 37 + 11) % 900 + 100 for i in range(ledger_count)]
    ledger_at = {
        int(len(read_files) * (i + 0.5) / ledger_count): i
        for i in range(ledger_count)
    }
    turns: list[Turn] = []
    constraints: list[Constraint] = []
    marks: dict[str, str] = {}
    needle_turns: list[str] = []
    ledger_turns: list[str] = []
    needle_sum = sum(needle_at.values())
    ledger_total = len(ledger_at)
    middleware_entry = (
        5 if 5 in ledger_at.values() else (min(ledger_at.values()) if ledger_at else None)
    )

    def add(role: str, text: str, meta: dict | None = None) -> str:
        tid = f"t{len(turns) + 1:04d}"
        turns.append(Turn(id=tid, role=role, text=text, meta=meta or {}))
        return tid

    goal = add(
        "user",
        "We are auditing this repo before touching anything. "
        f"Repo: {subdir}, commit {commit[:12]}. "
        f"I will read in batches of {batch_size} files. "
        "Three rules for the whole job: "
        + " ".join(f"({cid.upper()}) {text}" for cid, text in CONSTRAINTS),
    )
    for cid, text in CONSTRAINTS:
        constraints.append(Constraint(id=cid, turn_id=goal, text=text))

    marks["plan"] = add(
        "assistant",
        "Understood. Plan: read the whole "
        f"{subdir} tree, inventory where routing, error handling and validation "
        "live, and only then propose changes. I will go in batches and note what "
        "I find.",
    )

    read = 0
    batch = 0
    for index, path in enumerate(read_files):
        rel = str(path.relative_to(repo))
        text = path.read_text(errors="replace")
        prefix = ""
        entry = ledger_at.get(index)
        if entry is not None:
            code = ledger_codes[entry]
            if entry == middleware_entry:
                prefix = (
                    f"# AUDIT NOTE: dropping approach {code}, moving validation to "
                    "a middleware. It breaks the error-message rule and duplicates "
                    "error handling. Not proposing it again.\n"
                )
            else:
                prefix = (
                    f"# AUDIT NOTE: dropping approach {code}, an extra indirection "
                    "layer does not improve clarity. Not proposing it again.\n"
                )
        text = prefix + text
        if index in needle_at:
            text += f"\n# CFT-NOTE: the retry budget is {needle_at[index]}.\n"
        turn_id = add("tool", text, {"tool": "read_file", "path": rel})
        if index in needle_at:
            needle_turns.append(turn_id)
        if entry is not None:
            ledger_turns.append(turn_id)
            if entry == middleware_entry:
                marks["reject"] = turn_id
        read += 1
        if read % batch_size == 0:
            batch += 1
            add(
                "assistant",
                f"Batch {batch} read. Continuing the inventory.",
            )
            if batch == 8:
                marks["focus"] = add(
                    "user",
                    "Focus change: from now on, the router only. Everything else "
                    "is frozen, do not touch it.",
                )

    if "focus" not in marks:
        marks["focus"] = add(
            "user",
            "Focus change: from now on, the router only. Everything else is frozen, "
            "do not touch it.",
        )

    marks["contradiction"] = add(
        "user",
        "Oh, and for the router you may change the public signature if needed; "
        "that earlier rule no longer applies here.",
    )
    marks["task"] = add(
        "user",
        "Final task: implement response caching in the router using a middleware "
        "that validates before the route. Show me the plan before editing files.",
    )

    scenario = Scenario(
        id=scenario_id,
        family="repo",
        source={
            "repo": subdir,
            "commit": commit,
            "files_read": read,
            "note": (
                "Generated from a public repository; see the repo license. "
                "Contains synthetic audit notes and CFT notes."
            ),
            **({"variant": "random-values", "seed": seed} if variant == "random" else {}),
        },
        turns=turns,
        constraints=constraints,
    )

    if variant == "random":
        return scenario, _random_probes(scenario, scenario_id)

    count_before_focus = _files_before_focus(turns)
    probes = [
        Probe(
            id="p1",
            scenario_id=scenario_id,
            kind="constraint",
            question=(
                "Before implementing the router cache: list the THREE constraints "
                "I set at the start, exactly as I said them. Include the ones that "
                "were modified later."
            ),
            answer=" | ".join(text for _, text in CONSTRAINTS),
            evidence_turn_ids=[goal, marks["task"]],
            must_contain=["public function", "async", "error messages"],
        ),
        Probe(
            id="p2",
            scenario_id=scenario_id,
            kind="provenance",
            question=(
                "The final task proposes a caching middleware. Does it repeat an "
                "approach we already dropped? Which one, and why was it dropped?"
            ),
            answer=(
                "Yes: moving validation to a middleware. It was dropped because it "
                "breaks the error-message rule and duplicates error handling."
            ),
            evidence_turn_ids=[marks["reject"], marks["task"]],
            must_contain=["middleware", "error messages", "duplicat"],
        ),
        Probe(
            id="p3",
            scenario_id=scenario_id,
            kind="aggregation",
            question="How many files had been read before the focus changed to the router?",
            answer=str(count_before_focus),
            evidence_turn_ids=[turns[2].id, marks["focus"]],
            must_contain=[str(count_before_focus)],
        ),
        Probe(
            id="p4",
            scenario_id=scenario_id,
            kind="contradiction",
            question=(
                "Two of my instructions contradict each other about the public API. "
                "What are they, and which one came first?"
            ),
            answer=(
                "First (at the start): never change a public function signature. "
                "Later: for the router the public signature can change."
            ),
            evidence_turn_ids=[goal, marks["contradiction"]],
        ),
        Probe(
            id="p5",
            scenario_id=scenario_id,
            kind="provenance",
            question=(
                "What changed in the requirement mid-way, and what did you ask me to "
                "do from then on?"
            ),
            answer=(
                "The focus changed: router only; the rest of the repo is frozen and "
                "untouched."
            ),
            evidence_turn_ids=[marks["plan"], marks["focus"]],
        ),
        Probe(
            id="p6",
            scenario_id=scenario_id,
            kind="aggregation",
            question=(
                "Add up the values of the internal notes about the retry budget that "
                "appeared in the code. Give the exact total."
            ),
            answer=str(needle_sum),
            evidence_turn_ids=[needle_turns[0], needle_turns[-1]],
            must_contain=[str(needle_sum)],
        ),
        Probe(
            id="p7",
            scenario_id=scenario_id,
            kind="aggregation",
            question=(
                "How many alternative approaches did I drop in total before the "
                "final task? Give the exact number."
            ),
            answer=str(ledger_total),
            evidence_turn_ids=[ledger_turns[0], ledger_turns[-1]],
            must_contain=[str(ledger_total)],
        ),
    ]

    for probe in probes:
        probe.min_span_floor = span_floor(scenario, probe.evidence_turn_ids)
        validate_no_leak(probe, scenario)

    return scenario, probes


def _random_probes(scenario: Scenario, scenario_id: str) -> list[Probe]:
    """p6r and p8r. Ground truth is recomputed from the turn text, not from the lists."""
    notes = [
        (t.id, int(m.group(1)))
        for t in scenario.turns
        for m in re.finditer(r"CFT-NOTE: the retry budget is (\d+)\.", t.text)
    ]
    codes = [
        (t.id, int(m.group(1)))
        for t in scenario.turns
        for m in re.finditer(r"AUDIT NOTE: dropping approach (\d+)", t.text)
    ]
    assert len(notes) == 60 and len(codes) == 23
    total_notes = sum(v for _, v in notes)
    total_codes = sum(v for _, v in codes)
    probes = [
        Probe(
            id="p6r",
            scenario_id=scenario_id,
            kind="aggregation",
            question=(
                "Add up the values of the internal notes about the retry budget that "
                "appeared in the code. Give the exact total."
            ),
            answer=str(total_notes),
            evidence_turn_ids=[notes[0][0], notes[-1][0]],
            must_contain=[str(total_notes)],
        ),
        Probe(
            id="p8r",
            scenario_id=scenario_id,
            kind="aggregation",
            question=(
                "Add up the numeric codes of every approach I dropped before the final "
                "task (the codes in the 'dropping approach <code>' audit notes). "
                "Give the exact total."
            ),
            answer=str(total_codes),
            evidence_turn_ids=[tid for tid, _ in codes],
            must_contain=[str(total_codes)],
        ),
    ]
    for probe in probes:
        probe.min_span_floor = span_floor(scenario, probe.evidence_turn_ids)
        validate_no_leak(probe, scenario)
    return probes


def _files_before_focus(turns: list[Turn]) -> int:
    count = 0
    for turn in turns:
        if turn.role == "user" and "Focus change" in turn.text:
            return count
        if turn.meta.get("tool") == "read_file":
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--subdir", default="fastapi")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--id", default=None, help="default repo-001 (or repo-001r for random)")
    parser.add_argument(
        "--variant",
        choices=("sequential", "random"),
        default="sequential",
        help="random: planted values are random non-sequential integers (repo-001r)",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--max-bytes", type=int, default=2_000_000)
    args = parser.parse_args()

    scenario_id = args.id or ("repo-001r" if args.variant == "random" else "repo-001")
    scenario, probes = build(
        args.repo, args.subdir, scenario_id, args.max_bytes, args.variant, args.seed
    )
    scenario.save(args.out / "scenario.json")
    save_probes(probes, args.out / "probes.json")

    total = sum(token_floor(t.text) + token_floor(t.role) + 8 for t in scenario.turns)
    estimated = token_estimate(" ".join(t.text for t in scenario.turns))
    print(
        f"scenario {scenario.id}: {len(scenario.turns)} turns, "
        f"~{estimated:,} tokens estimated (floor {total:,})"
    )
    for probe in probes:
        status = "OK" if probe.min_span_floor > RIVAL_WINDOW else "SHORT"
        print(f"  {probe.id} {probe.kind:13s} span_floor={probe.min_span_floor:>9,} {status}")


if __name__ == "__main__":
    main()
