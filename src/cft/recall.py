"""cft recall: ask the whole original session(s) one question, in one request.

No index, no embeddings, no summaries. The session files are the memory. The answer must carry exact quotes;
code checks that every quote is an exact span of the cited turn and drops or flags the answer otherwise.
NOTE: this sends the full session contents to the Savant API.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path

from . import api
from .arms import history_text
from .diagnose import ESTIMATE_SAFETY, SAVANT_WINDOW, DiagnoseError, load_claude_session
from .scenario import Turn
from .tokens import token_estimate

SYSTEM = ("You answer questions about the complete original record of one or more agent sessions. "
          "Work only from the record. Turn ids look like [t0123] (or [s2:t0123] when several sessions are given).")
PROMPT = """{record}

QUESTION: {question}

Reply with one JSON object and nothing else:
{{"answer": "<short answer>", "abstain": false, "quotes": [{{"turn": "<turn id as written above>", "quote": "<text copied character for character from that turn>"}}]}}
If the record does not contain the answer, set "abstain" to true and "answer" to "". Never guess."""

Chat = Callable[..., dict]


def load_sessions(paths: list[Path]) -> list[Turn]:
    """Load Claude Code session files whole, oldest first. With several files, turn ids are prefixed s1:, s2:..."""
    ordered = sorted(paths, key=lambda p: p.stat().st_mtime)
    if len(ordered) == 1:
        return load_claude_session(ordered[0])
    turns: list[Turn] = []
    for n, path in enumerate(ordered, 1):
        turns += [Turn(id=f"s{n}:{t.id}", role=t.role, text=t.text) for t in load_claude_session(path)]
    return turns


def project_sessions(project: Path) -> list[Path]:
    files = sorted(project.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise DiagnoseError(f"no .jsonl session files in {project}")
    return files


def check_size(turns: list[Turn]) -> int:
    estimate = token_estimate(history_text(turns))
    if estimate * ESTIMATE_SAFETY > SAVANT_WINDOW:
        raise DiagnoseError(f"the sessions are about {estimate:,} tokens (estimate) and the model window is "
                            f"{SAVANT_WINDOW:,}; recall refuses to send more than the window. Use fewer sessions.")
    return estimate


def parse_answer(text: str) -> dict:
    """First JSON object in the reply (a code fence or extra text around it is fine)."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def verify(obj: dict, turns: list[Turn]) -> dict:
    """Keep only quotes that are exact spans of the cited turn. Status: abstained, verified, flagged, unsupported."""
    by_id = {t.id: t.text for t in turns}
    good, bad = [], []
    for q in obj.get("quotes") or []:
        turn, quote = str(q.get("turn", "")).strip("[] "), str(q.get("quote", ""))
        (good if quote and turn in by_id and quote in by_id[turn] else bad).append({"turn": turn, "quote": quote})
    answer = str(obj.get("answer", "")).strip()
    if obj.get("abstain") or not answer:
        status = "abstained"
    elif good and not bad:
        status = "verified"
    elif good:
        status = "flagged"  # some quotes were not exact spans and were dropped
    else:
        status = "unsupported"  # no exact quote backs the answer: do not trust it
    return {"status": status, "answer": answer, "quotes": good, "dropped_quotes": bad}


def recall(turns: list[Turn], question: str, chat: Chat = api.chat, max_tokens: int = 8000) -> dict:
    estimate = check_size(turns)
    prompt = PROMPT.format(record="COMPLETE RECORD:\n\n" + history_text(turns), question=question)
    r = chat(api.SAVANT, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
             max_tokens=max_tokens, reasoning_effort="low")
    out = verify(parse_answer(r["text"]), turns)
    out.update(raw=r["text"], tokens_in=r["usage"].get("prompt_tokens"), seconds=r["seconds"], estimate=estimate)
    return out


def render(out: dict) -> str:
    if out["status"] == "abstained":
        return "ABSTAINED: the record does not contain the answer (the tool did not guess)."
    lines = [f"ANSWER ({out['status']}): {out['answer']}"]
    for q in out["quotes"]:
        lines.append(f"  [{q['turn']}] \"{q['quote'][:300]}\"")
    if out["dropped_quotes"]:
        lines.append(f"  {len(out['dropped_quotes'])} quote(s) dropped: not an exact span of the cited turn.")
    if out["status"] == "unsupported":
        lines.append("  No exact quote backs this answer; treat it as unverified.")
    return "\n".join(lines)


def latest_file() -> Path:
    from .audit import latest_session  # noqa: PLC0415
    return latest_session()


def main(argv: list[str] | None = None, chat: Chat | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cft recall", description="Ask the whole original session(s) one question.")
    ap.add_argument("question")
    ap.add_argument("--latest", action="store_true", help="the most recently modified session under ~/.claude/projects")
    ap.add_argument("--session", type=Path, nargs="+", help="one or more Claude Code session .jsonl files")
    ap.add_argument("--project", type=Path, help="a project folder: all its sessions, oldest first")
    args = ap.parse_args(argv)
    try:
        if sum(bool(x) for x in (args.latest, args.session, args.project)) != 1:
            ap.error("give exactly one of --latest, --session or --project")
        paths = [latest_file()] if args.latest else args.session or project_sessions(args.project)
        for p in paths:
            print(f"using: {p}", file=sys.stderr)
        turns = load_sessions(paths)
        est = check_size(turns)
        print(f"{len(turns)} turns, about {est:,} tokens. Sending the full session contents to the Savant API.",
              file=sys.stderr)
        out = recall(turns, args.question, chat or api.chat)
    except (DiagnoseError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(render(out))
    return 0
