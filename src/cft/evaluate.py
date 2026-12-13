"""Scoring: exact checks plus an LLM judge for free-text answers."""

import re
from collections.abc import Callable

from .probe import Probe

# Outcomes of one answer. "empty" is not a wrong answer: the model ran out of output
# budget (reasoning tokens count against it) before it wrote a final answer.
OUTCOME_PASS = "pass"
OUTCOME_FAIL = "fail"
OUTCOME_EMPTY = "empty"
OUTCOME_LABELS = {
    OUTCOME_PASS: "pass",
    OUTCOME_FAIL: "wrong",
    OUTCOME_EMPTY: "empty: output budget",
}

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")

JUDGE_SYSTEM = "You are a strict evaluator. You compare facts, not style."


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def number_tokens(text: str) -> list[str]:
    """Digit runs in `text`, with thousands separators removed ("11,914" -> "11914")."""
    plain = _THOUSANDS.sub("", text)
    return "".join(ch if ch.isdigit() else " " for ch in plain).split()


def exact_number_check(probe: Probe, answer: str) -> bool | None:
    """For aggregation probes: is the reference number in the answer?

    Thousands separators are ignored, so "11,914" matches 11914. Returns None when
    the probe has no numeric answer.
    """
    reference = probe.answer.strip()
    if not reference.isdigit():
        return None
    return reference in number_tokens(answer)


def judge_prompt(probe: Probe, answer: str) -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                "REFERENCE ANSWER:\n"
                f"{probe.answer}\n\n"
                "AGENT ANSWER:\n"
                f"{answer}\n\n"
                "Does the agent answer contain ALL the key facts of the reference, "
                "with the exact numbers? Reply YES or NO on the first line, and the "
                "missing facts on the second line."
            ),
        },
    ]


def parse_judge(text: str) -> tuple[bool, str]:
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    first = normalize(lines[0]) if lines else ""
    passed = first.startswith("yes")
    missing = lines[1] if len(lines) > 1 else ""
    return passed, missing


def key_fact_check(probe: Probe, answer: str) -> tuple[list[str], list[str]]:
    """Deterministic check: (missing required facts, forbidden facts present)."""
    text = normalize(answer)
    tokens = number_tokens(answer)

    def present(fact: str) -> bool:
        if fact.strip().isdigit():  # a number matches as a whole number, separators ignored
            return fact.strip() in tokens
        return normalize(fact) in text

    missing = [fact for fact in probe.must_contain if not present(fact)]
    forbidden = [fact for fact in probe.must_not_contain if present(fact)]
    return missing, forbidden


def classify(correct: bool, answer: str, finish_reason: str | None = None) -> str:
    """pass, fail, or empty (no final answer: output budget exhausted)."""
    if correct:
        return OUTCOME_PASS
    if not answer.strip() or finish_reason == "length":
        return OUTCOME_EMPTY
    return OUTCOME_FAIL


def evaluate(
    probe: Probe, answer: str, judge: Callable[[list[dict]], str]
) -> dict:
    exact = exact_number_check(probe, answer)
    missing, forbidden = key_fact_check(probe, answer)
    if probe.must_contain or probe.must_not_contain:
        passed = not missing and not forbidden
        judge_note = ""
    else:
        passed, judge_note = parse_judge(judge(judge_prompt(probe, answer)))
    return {
        "exact": exact,
        "judge": passed,
        "missing": "; ".join(missing + [f"forbidden: {f}" for f in forbidden]) or judge_note,
        "correct": passed and (exact is not False),
    }
