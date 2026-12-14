"""Diagnose your own agent history: lost context or bad reasoning?

Replays one question with the same model under three context policies (the full
history in one request, compaction at a window, retrieval at a window) and says
which part to fix. Arms are the ones in `cft.arms`; nothing is re-implemented here.
"""

import argparse
import json
import re
import sys
import time
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from .api import DEFAULT_MAX_TOKENS, SAVANT, chat
from .arms import compact_arm, full_arm, history_text, rag_arm
from .evaluate import OUTCOME_EMPTY, OUTCOME_FAIL, OUTCOME_LABELS, OUTCOME_PASS, classify
from .probe import Probe
from .scenario import Scenario, Turn
from .summary import make_summarizer
from .tokens import token_estimate

SAVANT_WINDOW = 4_000_000
# The chars/4 estimate ran about 12% under the API count on the bundled history.
ESTIMATE_SAFETY = 1.15
ARMS = (("Full", "A"), ("Compaction", "B"), ("Retrieval", "C"))

VERDICT_LOST = (
    "LOST CONTEXT: the answer needs information your memory policy dropped at {window}. "
    "Fix memory before you switch models."
)
VERDICT_MODEL = (
    "NOT A MEMORY PROBLEM (or the history does not contain the answer): even with "
    "everything in view the model missed it. More context will not fix this."
)
VERDICT_OK = "NOT CONTEXT-SENSITIVE at {window}: this question survives your memory policy."

ChatFn = Callable[..., dict]


class DiagnoseError(Exception):
    pass


# ---------- input adapters ----------


def load_history(path: Path) -> list[Turn]:
    """JSONL, one object per line with `role` and `content` (string)."""
    turns: list[Turn] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise DiagnoseError(f"{path}:{number}: not valid JSON ({error.msg})") from error
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            raise DiagnoseError(f"{path}:{number}: needs a string 'role'")
        if not isinstance(item.get("content"), str):
            raise DiagnoseError(f"{path}:{number}: needs a string 'content'")
        turns.append(Turn(id=f"t{len(turns) + 1:04d}", role=item["role"], text=item["content"]))
    return turns


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict)]
        return "\n".join(p for p in parts if isinstance(p, str))
    return ""


def load_claude_session(path: Path) -> list[Turn]:
    """Flatten a Claude Code session .jsonl into turns. Unknown records are skipped."""
    pairs: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or record.get("type") not in ("user", "assistant"):
            continue
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        role = record["type"]
        content = message.get("content")
        if isinstance(content, str):
            pairs.append((role, content))
            continue
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                pairs.append((role, str(block.get("text", ""))))
            elif kind == "tool_use":
                call = json.dumps(block.get("input", {}), ensure_ascii=False)
                pairs.append((role, f"[tool call: {block.get('name', '?')}] {call}"))
            elif kind == "tool_result":
                pairs.append(("tool", _result_text(block.get("content"))))
    return [
        Turn(id=f"t{i:04d}", role=role, text=text)  # type: ignore[arg-type]
        for i, (role, text) in enumerate((p for p in pairs if p[1].strip()), 1)
    ]


# ---------- answer matching ----------

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[float]:
    out = set()
    for raw in _NUMBER.findall(text):
        try:
            out.add(float(raw.replace(",", "")))
        except ValueError:
            continue
    return out


def _norm(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace (so "Vacío" equals "vacio")."""
    text = unicodedata.normalize("NFKD", text.replace("\u2019", "'").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.split())


# An abstention is never a correct answer, even when the expected value appears inside it
# ("I cannot determine whether it was 0.168.0"). English and Spanish, accent-free forms.
_ABSTAIN = re.compile(
    r"(?:can ?not|can't|couldn't|unable to|not able to|won't|do not|don't|doesn't|does not)"
    r" (?:reliably |exactly |precisely )?(?:determine|say|tell|recall|remember|reproduce|quote|confirm|know|state|answer|provide)"
    r"|not enough (?:information|info|context|data)|insufficient (?:information|context|data)"
    r"|no way to (?:know|tell|determine)|\bunknown\b|\bi'?m not sure\b|\bi have no (?:record|way)\b"
    r"|i (?:don't|do not) have (?:that|the|this|any)\b[^.]{0,40}(?:in my context|retain|record|history|information|data)"
    r"|(?:isn't|is not|aren't|are not|not) in (?:the )?(?:history|context|what i retain)"
    r"|no (?:puedo|podria|pude|se) (?:determinar|decir|decirte|confirmar|saber|recordar|reproducir|responder|dar)"
    r"|no (?:tengo|conservo|dispongo de|cuento con) (?:el|la|ese|esa|esos|esas|este|esta|informacion|datos?|suficiente)"
    r"|no (?:hay|tengo) (?:suficiente )?(?:informacion|datos) (?:suficiente|para)"
    r"|informacion insuficiente|\bdesconocid[oa]\b|\bno lo se\b|\bno estoy segur[oa]\b"
    r"|no (?:esta|estan|quedo|quedaron|sobrevivio) (?:en )?(?:el )?(?:historial|contexto)"
)

# Same expected value in the other language (the audit runs on mixed-language sessions).
_ALIASES = {"empty": ("vacio", "vacia", "vacios", "vacias", "sin contenido"), "none": ("ninguno", "ninguna", "nada")}


def abstains(answer: str) -> bool:
    return _ABSTAIN.search(_norm(answer)) is not None


def matches(answer: str, expect: str | None, expect_regex: str | None) -> bool:
    """Strict check: an abstention fails even if the expected value appears in it;
    matching ignores case and accents and accepts the Spanish form of a few common words."""
    if abstains(answer):
        return False
    folded = _norm(answer)
    if expect_regex is not None and any(
        re.search(expect_regex, t, re.IGNORECASE | re.DOTALL) for t in (answer, folded)
    ):
        return True
    if expect is None:
        return False
    wanted = _numbers(expect.strip())
    if wanted and _NUMBER.fullmatch(expect.strip().replace(" ", "")):
        return bool(wanted & _numbers(answer))
    target = _norm(expect)
    return any(w in folded for w in (target, *_ALIASES.get(target, ())))


# ---------- running ----------


def with_retry(call: ChatFn, attempts: int = 6, pause: Callable[[float], None] = time.sleep):
    def wrapped(*args, **kwargs):
        for attempt in range(attempts):
            try:
                return call(*args, **kwargs)
            except RuntimeError as error:
                if "HTTP 429" not in str(error) or attempt == attempts - 1:
                    raise
                pause(min(60, 5 * 2**attempt))

    return wrapped


def decide(arms: dict[str, dict]) -> str | None:
    """Verdict key from per-arm results, or None if any call errored."""
    if any(r["errors"] for r in arms.values()):
        return None
    full = arms["Full"]
    if full["passes"] < full["repeats"]:
        return "model"
    if any(r["passes"] < r["repeats"] for n, r in arms.items() if n != "Full"):
        return "lost"
    return "ok"


def run_diagnose(
    turns: list[Turn],
    question: str,
    expect: str | None,
    expect_regex: str | None,
    window: int,
    repeats: int,
    call: ChatFn | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict:
    scenario = Scenario(id="diagnose", family="user", source={}, turns=turns, constraints=[])
    probe = Probe("q", "diagnose", "aggregation", question, expect or "", [])
    call = with_retry(call or chat)
    summarize = make_summarizer(call, SAVANT, max_tokens)
    builders = {
        "Full": lambda: full_arm(scenario, probe),
        "Compaction": lambda: compact_arm(scenario, probe, summarize, budget=window),
        "Retrieval": lambda: rag_arm(scenario, probe, budget=window),
    }
    arms: dict[str, dict] = {}
    for name, _ in ARMS:
        runs, errors = [], []
        for _ in range(repeats):
            try:
                messages = builders[name]()
                response = call(SAVANT, messages, max_tokens=max_tokens)
                correct = matches(response["text"], expect, expect_regex)
                runs.append(
                    {
                        "answer": response["text"],
                        "correct": correct,
                        "outcome": classify(correct, response["text"], response.get("finish_reason")),
                        "tokens_in": response["usage"].get("prompt_tokens"),
                        "seconds": response["seconds"],
                    }
                )
            except Exception as error:  # noqa: BLE001 - report, never crash mid-table
                errors.append(str(error))
        arms[name] = {
            "passes": sum(r["correct"] for r in runs),
            "empty": sum(r["outcome"] == OUTCOME_EMPTY for r in runs),
            "repeats": repeats,
            "runs": runs,
            "errors": errors,
        }
    key = decide(arms)
    verdicts = {"lost": VERDICT_LOST, "model": VERDICT_MODEL, "ok": VERDICT_OK}
    return {
        "question": question,
        "expect": expect,
        "expect_regex": expect_regex,
        "window": window,
        "repeats": repeats,
        "max_tokens": max_tokens,
        "turns": len(turns),
        "estimated_tokens": token_estimate(history_text(turns)),
        "arms": arms,
        "verdict_key": key,
        "verdict": verdicts[key].format(window=f"{window:,}") if key else None,
    }


def _answer_cell(run: dict) -> str:
    if run["outcome"] == OUTCOME_EMPTY:
        return OUTCOME_LABELS[OUTCOME_EMPTY]
    label = "ok" if run["outcome"] == OUTCOME_PASS else OUTCOME_LABELS[OUTCOME_FAIL]
    return label + ": " + " ".join(run["answer"].replace("*", "").split())[:28]


def render_table(result: dict) -> str:
    rows = [("arm", "passes", "answers", "tokens in", "seconds")]
    for name, arm in result["arms"].items():
        runs = arm["runs"]
        answers = ", ".join(
            _answer_cell(r)
            for r in runs
        )
        tokens = ", ".join(str(r["tokens_in"]) for r in runs)
        secs = ", ".join(f"{r['seconds']:.0f}" for r in runs)
        if arm["errors"]:
            answers += f" ({len(arm['errors'])} ERROR)"
        rows.append((name, f"{arm['passes']}/{arm['repeats']}", answers, tokens, secs))
    widths = [max(len(row[i]) for row in rows) for i in range(5)]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cft diagnose",
        description="Is it lost context or bad reasoning? Replay a question over your own history.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--history", type=Path, help="JSONL, one {role, content} object per line")
    source.add_argument("--claude-session", type=Path, help="Claude Code session .jsonl")
    parser.add_argument("--question", required=True)
    parser.add_argument("--expect", help="known right answer (normalized substring or number)")
    parser.add_argument("--expect-regex", help="regex the right answer must match")
    parser.add_argument("--window", type=int, default=64_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="output budget per answer, reasoning included (default %(default)s)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.expect is None and args.expect_regex is None:
        parser.error("give --expect or --expect-regex")

    try:
        path = args.history or args.claude_session
        turns = load_history(path) if args.history else load_claude_session(path)
        if not turns:
            raise DiagnoseError(f"{path}: no turns found")
        estimate = token_estimate(history_text(turns))
        if estimate * ESTIMATE_SAFETY > SAVANT_WINDOW:
            print(
                f"STOP: the history is about {estimate:,} tokens (estimate) and Savant's "
                f"window is {SAVANT_WINDOW:,}. It cannot be replayed in one request.",
                file=sys.stderr,
            )
            return 1
        print(f"{len(turns)} turns, about {estimate:,} tokens. Window {args.window:,}, "
              f"{args.repeats} repeats.", flush=True)
        result = run_diagnose(
            turns,
            args.question,
            args.expect,
            args.expect_regex,
            args.window,
            args.repeats,
            max_tokens=args.max_tokens,
        )
    except (DiagnoseError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    out_dir = args.out or Path("results") / f"diagnose-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnose.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(render_table(result))
    if result["verdict"] is None:
        errors = [e for a in result["arms"].values() for e in a["errors"]]
        print(f"NO VERDICT: {len(errors)} call(s) failed, first: {errors[0][:200]}", file=sys.stderr)
        return 1
    print(result["verdict"])
    empties = sum(a["empty"] for a in result["arms"].values())
    if empties:
        print(
            f"NOTE: {empties} answer(s) were empty (output budget {args.max_tokens:,} spent "
            "on reasoning); they count as not passing. Raise --max-tokens to rule that out."
        )
    print(f"wrote {out_dir / 'diagnose.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
