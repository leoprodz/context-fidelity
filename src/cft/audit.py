"""Audit what a real compaction dropped.

`cft audit <session>` needs no prepared question. A Claude Code session that was compacted
holds three parts: BEFORE (the turns the summary replaced), SUMMARY (the compaction text the
agent carried on with) and AFTER. To find what the summary lost you must read BEFORE whole,
so one long-context request does that:

1. Split the session at the compaction and print the sizes.
2. One request holds BEFORE and SUMMARY and proposes up to 20 items BEFORE contains and the
   summary drops, changes or blurs, each with a quote, the turn id and a check question.
3. Code, no model: drop items whose quote is not exactly in the cited turn, and items whose
   expected answer already appears in SUMMARY.
4. Replay each survivor, repeated, in two views: (a) what the agent really had after the
   compaction (SUMMARY plus the AFTER turns that fit the window), (b) the whole history in
   one request. CONFIRMED LOST: (b) right every time and (a) wrong every time.
5. For confirmed items, pin the cited turn verbatim into view (a) and replay: FIX VERIFIED or not.
"""

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import api
from .api import DEFAULT_MAX_TOKENS, SAVANT, chat, savant_is_free
from .arms import SYSTEM, full_arm, history_text, pack_recent, question_block
from .diagnose import ESTIMATE_SAFETY, SAVANT_WINDOW, DiagnoseError, _norm, load_claude_session, load_history, matches
from .probe import Probe
from .scenario import Scenario, Turn
from .tokens import token_estimate

CLIENT_TIMEOUT = 600  # seconds per request; one retry on a timeout
MAX_ITEMS = 20
RATE_LIMIT_WAIT = 40  # seconds to wait after an HTTP 429, then retry
RATE_LIMIT_TRIES = 5
DEFAULT_WINDOW = 200_000
SUMMARY_MARKER = "This session is being continued from a previous conversation"

PROPOSE_SYSTEM = (
    "You audit the compaction of an AI agent's work session. You are given the full text of the "
    "turns that were compacted (BEFORE) and the summary that replaced them (SUMMARY). Read BEFORE "
    "whole. Answer with JSON only."
)

PROPOSE_INSTRUCTIONS = """Task: list at most {max_items} items that BEFORE contains and that SUMMARY drops, changes or blurs, and that an agent continuing the work could need. Cover these kinds: instructions and constraints given by the user, decisions and their reasons, exact values (numbers, names, paths), things that were tried and failed, open tasks. Prefer items a later step of the work would actually depend on. Skip anything SUMMARY already states correctly.

Output a JSON array and nothing else. Each element is an object with exactly these keys:
- "turn": the id of the turn in BEFORE that holds the item, written like "t0012" (the ids are in the [brackets] before each turn)
- "quote": an exact, contiguous quote from that one turn, copied character for character, at most 200 characters, no line breaks
- "summary_says": what SUMMARY says about it instead, or "nothing"
- "question": one self-contained check question that someone holding the full history could answer, without giving the answer away
- "answer": the short expected answer (a number, a name, a path or a few words) that appears verbatim in a correct reply

BEFORE ({before_turns} turns):

{before}

SUMMARY (the compaction text the agent carried on with):

{summary}

Now output the JSON array."""


class AuditError(Exception):
    pass


# ---------- splitting ----------


def split_session(turns: list[Turn], summary_turn: int | None = None) -> tuple[list[Turn], Turn, list[Turn]]:
    """(BEFORE, SUMMARY turn, AFTER). summary_turn is 1-based; found by its marker text if None."""
    if summary_turn is None:
        for i, turn in enumerate(turns, 1):
            if turn.role == "user" and turn.text.lstrip().startswith(SUMMARY_MARKER):
                summary_turn = i
                break
        else:
            raise AuditError("no compaction found in this session (no turn starts with "
                             f"\"{SUMMARY_MARKER}\"); pass --history and --summary-turn for other agents")
    if not 2 <= summary_turn <= len(turns):
        raise AuditError(f"--summary-turn {summary_turn} is outside 2..{len(turns)}")
    return turns[: summary_turn - 1], turns[summary_turn - 1], turns[summary_turn:]


# ---------- checks, no model ----------


def parse_items(text: str) -> list[dict]:
    """The JSON array in a model reply (fences and chatter tolerated). Raises AuditError."""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        raise AuditError("the proposal reply holds no JSON array")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as error:
        raise AuditError(f"the proposal reply is not valid JSON ({error.msg})") from error
    return [d for d in data if isinstance(d, dict)]


def _clean(item: dict) -> dict | None:
    out = {k: item.get(k) for k in ("turn", "quote", "summary_says", "question", "answer")}
    if not all(isinstance(out[k], str) and out[k].strip() for k in ("turn", "quote", "question", "answer")):
        return None
    out["turn"] = out["turn"].strip().strip("[]")
    out["summary_says"] = str(out["summary_says"] or "nothing")
    return out


def _in_text(answer: str, text: str) -> bool:
    """Is the expected answer in text? Numbers must stand alone (6 is not in 2026)."""
    wanted = _norm(answer)
    if re.fullmatch(r"-?\d[\d,]*(\.\d+)?", wanted):
        return re.search(r"(?<![\w.,])" + re.escape(wanted) + r"(?![\w]|[.,]\d)", text.lower()) is not None
    return wanted in _norm(text)


def check_items(raw: list[dict], before: list[Turn], summary: str) -> dict:
    """Keep items with a quote that is exactly in the cited BEFORE turn and an answer SUMMARY lacks."""
    by_id = {t.id: t for t in before}
    kept, dropped = [], {"malformed": 0, "quote_not_in_turn": 0, "answer_in_summary": 0, "duplicate": 0}
    seen: set[tuple[str, str]] = set()
    for item in raw[:MAX_ITEMS]:
        clean = _clean(item)
        if clean is None:
            dropped["malformed"] += 1
        elif clean["turn"] not in by_id or clean["quote"] not in by_id[clean["turn"]].text:
            dropped["quote_not_in_turn"] += 1
        elif _in_text(clean["answer"], summary):
            dropped["answer_in_summary"] += 1
        elif (clean["turn"], clean["question"]) in seen:
            dropped["duplicate"] += 1
        else:
            seen.add((clean["turn"], clean["question"]))
            kept.append(clean)
    return {"proposed": min(len(raw), MAX_ITEMS), "extra_ignored": max(0, len(raw) - MAX_ITEMS),
            "kept": kept, "dropped": dropped}


def classify(a: dict, b: dict) -> str:
    """a, b: {"passes", "repeats", "errors"} for view (a) and view (b)."""
    if a["errors"] or b["errors"]:
        return "error"
    if b["passes"] == 0:
        return "not answerable"
    if a["passes"] == a["repeats"]:
        return "not lost"
    if b["passes"] == b["repeats"] and a["passes"] == 0:
        return "confirmed lost"
    return "unstable"


# ---------- views ----------


def view_a(summary: str, after: list[Turn], question: str, window: int, pins: list[Turn] | None = None) -> list[dict]:
    """What the agent really had: the summary plus the newest AFTER turns that fit the window."""
    pin_text = ""
    if pins:
        pin_text = "PINNED TURNS (verbatim, always kept):\n\n" + history_text(pins) + "\n"
    budget = max(0, window - token_estimate(summary) - token_estimate(pin_text))
    recent = pack_recent(after, budget)
    content = (
        pin_text
        + "SUMMARY OF THE EARLIER HISTORY (the compaction the agent carried):\n"
        + summary
        + "\n\nRECENT HISTORY (verbatim):\n\n"
        + history_text(recent)
        + question_block(Probe("q", "audit", "aggregation", question, "", []))
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def view_b(turns: list[Turn], question: str) -> list[dict]:
    scenario = Scenario(id="audit", family="user", source={}, turns=turns, constraints=[])
    return full_arm(scenario, Probe("q", "audit", "aggregation", question, "", []))


# ---------- the lab: every call logged, resumable ----------


class Lab:
    def __init__(self, call, out: Path, max_tokens: int, concurrency: int, guard, wait=time.sleep):
        self.call, self.max_tokens, self.guard, self.wait = call, max_tokens, guard, wait
        self.pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
        self.lock = threading.Lock()
        self.calls = self.tokens_in = 0
        self.seconds = 0.0
        self.retries: list[str] = []
        self.cache: dict[str, dict] = {}
        out.mkdir(parents=True, exist_ok=True)
        self.log_path = out / "calls.jsonl"
        if self.log_path.exists():
            for line in self.log_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("answer") and not rec.get("error"):
                        self.cache[rec["key"]] = rec

    def map(self, fn, items):
        if items:
            self.guard()
        return list(self.pool.map(fn, items))

    def _invoke(self, messages: list[dict], effort: str | None = None) -> dict:
        extra = {"reasoning_effort": effort} if effort else {}
        timed_out = False
        for attempt in range(RATE_LIMIT_TRIES + 1):
            try:
                return self.call(SAVANT, messages, max_tokens=self.max_tokens, **extra)
            except RuntimeError as error:
                if "HTTP 429" not in str(error) or attempt == RATE_LIMIT_TRIES:
                    raise
                with self.lock:
                    self.retries.append("HTTP 429, waited %d s" % RATE_LIMIT_WAIT)
                self.wait(RATE_LIMIT_WAIT)
            except OSError as error:
                if timed_out or not (isinstance(error, TimeoutError) or "timed out" in str(error)):
                    raise
                timed_out = True
                with self.lock:
                    self.retries.append("client timeout, retried once")
        raise AssertionError("unreachable")

    def ask(self, tag: str, kind: str, messages: list[dict], expect: str | None, item: int | None,
            effort: str | None = None) -> dict:
        digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:20]
        key = f"{kind}:{tag}:{digest}"
        with self.lock:
            if key in self.cache:
                rec = self.cache[key]
                if expect is not None and not rec.get("error"):
                    rec["pass"] = matches(rec["answer"], expect, None)  # re-grade with the current matcher
                return rec
        rec: dict = {"key": key, "kind": kind, "item": item}
        try:
            response = self._invoke(messages, effort)
            rec.update(answer=response["text"], tokens_in=response["usage"].get("prompt_tokens"),
                       seconds=response["seconds"], finish_reason=response.get("finish_reason"))
            rec["pass"] = None if expect is None else matches(response["text"], expect, None)
        except Exception as error:  # noqa: BLE001 - recorded, never crashes the audit
            rec.update(answer="", error=str(error)[:300], seconds=0.0, tokens_in=0, **{"pass": None})
        with self.lock:
            self.calls += 1
            self.tokens_in += rec.get("tokens_in") or 0
            self.seconds += rec.get("seconds") or 0.0
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if not rec.get("error") and rec.get("answer"):
                self.cache[key] = rec
        return rec


def _tally(runs: list[dict]) -> dict:
    return {"passes": sum(r["pass"] is True for r in runs), "repeats": len(runs),
            "errors": sum(bool(r.get("error")) or r["pass"] is None for r in runs),
            "answers": [" ".join(r["answer"].split())[:70] for r in runs]}


# ---------- the whole run ----------


def propose(lab: Lab, before: list[Turn], summary: str, effort: str | None = None) -> tuple[list[dict], dict]:
    prompt = PROPOSE_INSTRUCTIONS.format(max_items=MAX_ITEMS, before_turns=len(before),
                                         before=history_text(before), summary=summary)
    messages = [{"role": "system", "content": PROPOSE_SYSTEM}, {"role": "user", "content": prompt}]
    last = "no reply"
    for attempt in range(2):  # one retry if the reply is cut off or not JSON
        rec = lab.ask(f"propose{attempt}", "propose", messages, None, None, effort)
        if rec.get("error"):
            last = rec["error"]
            continue
        try:
            return parse_items(rec["answer"]), rec
        except AuditError as error:
            last = f"{error} (finish_reason {rec.get('finish_reason')})"
    raise AuditError(f"the proposal call failed: {last}")


def run_audit(turns: list[Turn], summary_turn: int | None, window: int, repeats: int, call, out: Path,
              concurrency: int = 3, max_tokens: int = DEFAULT_MAX_TOKENS, guard=lambda: None,
              wait=time.sleep, propose_effort: str | None = None) -> dict:
    started = time.time()
    before, summary_t, after = split_session(turns, summary_turn)
    summary = summary_t.text
    sizes = {"turns": len(turns), "before_turns": len(before), "before_tokens": token_estimate(history_text(before)),
             "summary_turn": turns.index(summary_t) + 1, "summary_tokens": token_estimate(summary),
             "after_turns": len(after), "after_tokens": token_estimate(history_text(after)),
             "total_tokens": token_estimate(history_text(turns)), "window": window}
    result: dict = {"sizes": sizes, "repeats": repeats}
    lab = Lab(call, out, max_tokens, concurrency, guard, wait)
    raw, _ = propose(lab, before, summary, propose_effort)
    checked = check_items(raw, before, summary)
    result["proposal"] = {k: checked[k] for k in ("proposed", "extra_ignored", "dropped")}
    items = checked["kept"]
    result["proposal"]["survivors"] = len(items)
    by_id = {t.id: t for t in before}
    jobs = [(i, view, r) for i in range(len(items)) for view in ("a", "b") for r in range(repeats)]

    def replay(job):
        i, view, r = job
        question, expect = items[i]["question"], items[i]["answer"]
        messages = view_a(summary, after, question, window) if view == "a" else view_b(turns, question)
        return lab.ask(f"{i}:{view}:{r}", view, messages, expect, i)

    runs = lab.map(replay, jobs) if items else []
    grouped: dict[tuple[int, str], list[dict]] = {}
    for (i, view, _), rec in zip(jobs, runs, strict=True):
        grouped.setdefault((i, view), []).append(rec)
    for i, item in enumerate(items):
        item["a"], item["b"] = _tally(grouped[(i, "a")]), _tally(grouped[(i, "b")])
        item["verdict"] = classify(item["a"], item["b"])
    confirmed = [(i, it) for i, it in enumerate(items) if it["verdict"] == "confirmed lost"]

    def fix(job):
        i, r = job
        pin = by_id[items[i]["turn"]]
        return lab.ask(f"{i}:fix:{r}", "fix", view_a(summary, after, items[i]["question"], window, [pin]),
                       items[i]["answer"], i)

    fix_jobs = [(i, r) for i, _ in confirmed for r in range(repeats)]
    fix_runs = lab.map(fix, fix_jobs) if fix_jobs else []
    for (i, _), rec in zip(fix_jobs, fix_runs, strict=True):
        items[i].setdefault("_fix", []).append(rec)
    for i, item in confirmed:
        item["fix"] = _tally(item.pop("_fix"))
        item["fix_verified"] = item["fix"]["passes"] == item["fix"]["repeats"] and not item["fix"]["errors"]
        item["pin"] = {"turn": item["turn"], "quote": item["quote"]}
    result["items"] = items
    counts = {name: sum(it["verdict"] == name for it in items)
              for name in ("confirmed lost", "not lost", "not answerable", "unstable", "error")}
    result["counts"] = {**counts, "fix_verified": sum(bool(it.get("fix_verified")) for it in items)}
    result["totals"] = {"model_calls": lab.calls, "tokens_in": lab.tokens_in,
                        "model_seconds": round(lab.seconds, 1), "seconds": round(time.time() - started, 1),
                        "retries": lab.retries}
    return result


# ---------- output ----------


def render(result: dict, out: Path) -> str:
    s, p, c, t = result["sizes"], result["proposal"], result["counts"], result["totals"]
    lines = [
        f"Session: {s['turns']} turns, about {s['total_tokens']:,} tokens. Compaction at turn {s['summary_turn']}.",
        f"BEFORE:  {s['before_turns']} turns, about {s['before_tokens']:,} tokens (what the summary replaced)",
        f"SUMMARY: about {s['summary_tokens']:,} tokens (what the agent carried)",
        f"AFTER:   {s['after_turns']} turns, about {s['after_tokens']:,} tokens. View (a) window {s['window']:,}.",
        f"Proposed {p['proposed']} items. Dropped by code: {p['dropped']['quote_not_in_turn']} quote not in the "
        f"cited turn, {p['dropped']['answer_in_summary']} answer already in SUMMARY, "
        f"{p['dropped']['malformed']} malformed, {p['dropped']['duplicate']} duplicate. "
        f"{p['survivors']} left to replay, {result['repeats']} repeats per view.",
        "",
    ]
    for n, it in enumerate(result["items"], 1):
        a, b = it["a"], it["b"]
        lines.append(f"{n}. [{it['turn']}] {it['verdict'].upper()}  (a) summary+after {a['passes']}/{a['repeats']}, "
                     f"(b) whole history {b['passes']}/{b['repeats']}")
        lines.append(f"   Q: {it['question']}  Expected: {it['answer']}")
        lines.append(f"   Quote: \"{it['quote'][:140]}\"  Summary says: {it['summary_says'][:100]}")
    confirmed = [it for it in result["items"] if it["verdict"] == "confirmed lost"]
    lines.append("")
    lines.append(f"RESULT: {c['confirmed lost']} confirmed lost, {c['not lost']} not lost after all, "
                 f"{c['not answerable']} not answerable, {c['unstable']} unstable, {c['error']} errored.")
    if confirmed:
        lines.append("PIN THESE TURNS: " + ", ".join(it["pin"]["turn"] for it in confirmed))
        for it in confirmed:
            f = it["fix"]
            if f is None:
                lines.append(f"  {it['pin']['turn']}: \"{it['pin']['quote'][:140]}\"  FIX NOT RUN (no saved replay)")
                continue
            state = "FIX VERIFIED" if it["fix_verified"] else "FIX NOT VERIFIED"
            lines.append(f"  {it['pin']['turn']}: \"{it['pin']['quote'][:140]}\"  {state} {f['passes']}/{f['repeats']}")
    else:
        lines.append("Nothing to pin: this compaction lost nothing the audit could confirm.")
    lines.append(f"{t['model_calls']} model calls, {t['tokens_in']:,} input tokens, {t['seconds']:.0f} s. "
                 f"Log and audit.json in {out}")
    return "\n".join(lines)


def latest_session(root: Path | None = None) -> Path:
    """Most recently modified Claude Code session file: <root>/<project>/<session>.jsonl. Read only."""
    root = root or Path.home() / ".claude" / "projects"
    files = [f for f in root.glob("*/*.jsonl") if f.is_file()] if root.is_dir() else []
    if not files:
        raise AuditError(f"no Claude Code session files found under {root}")
    return max(files, key=lambda f: f.stat().st_mtime)


def rescore(folder: Path) -> dict:
    """Re-grade a saved run (audit.json + calls.jsonl) with the current strict matcher. No model calls.

    Items that become CONFIRMED LOST with no saved pin replay are marked fix_verified=None (not run)."""
    result = json.loads((folder / "audit.json").read_text())
    runs: dict[tuple[int, str], dict[str, dict]] = {}
    for line in (folder / "calls.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec.get("item") is not None and rec.get("kind") in ("a", "b", "fix") and not rec.get("error"):
            runs.setdefault((rec["item"], rec["kind"]), {})[rec["key"]] = rec
    for i, item in enumerate(result["items"]):
        def tally(kind: str, i: int = i, item: dict = item) -> dict | None:
            recs = list(runs.get((i, kind), {}).values())
            if not recs:
                return None
            ok = [matches(r["answer"], item["answer"], None) for r in recs]
            return {"passes": sum(ok), "repeats": len(ok), "errors": 0,
                    "answers": [" ".join(r["answer"].split())[:70] for r in recs]}
        item["a"], item["b"] = tally("a") or item["a"], tally("b") or item["b"]
        item["verdict"] = classify(item["a"], item["b"])
        fix = tally("fix")
        if item["verdict"] == "confirmed lost":
            item["fix"] = fix
            item["fix_verified"] = None if fix is None else fix["passes"] == fix["repeats"]
            item["pin"] = {"turn": item["turn"], "quote": item["quote"]}
        else:
            for k in ("fix", "fix_verified", "pin"):
                item.pop(k, None)
    counts = {name: sum(it["verdict"] == name for it in result["items"])
              for name in ("confirmed lost", "not lost", "not answerable", "unstable", "error")}
    result["counts"] = {**counts, "fix_verified": sum(it.get("fix_verified") is True for it in result["items"])}
    logged = [json.loads(x) for x in (folder / "calls.jsonl").read_text().splitlines() if x.strip()]
    old = result.get("totals")
    if old and len(logged) > old["model_calls"]:  # calls added by a later resume of the same folder
        extra = logged[old["model_calls"]:]
        result["totals"] = {**old, "model_calls": len(logged),
                            "tokens_in": old["tokens_in"] + sum(r.get("tokens_in") or 0 for r in extra),
                            "seconds": round(old["seconds"] + sum(r.get("seconds") or 0 for r in extra), 1)}
    return result


def restore_note(result: dict) -> str:
    """A short markdown note to paste into the session after the compaction. Confirmed-lost items only."""
    lost = [it for it in result["items"] if it["verdict"] == "confirmed lost"]
    verified = [it for it in lost if it.get("fix_verified") is True]
    unverified = [it for it in lost if it.get("fix_verified") is not True]

    def line(it: dict) -> str:
        return (f"- {it['question']} Answer: {it['answer']}. "
                f"Exact quote from turn {it['turn']}: \"{it['quote']}\"")

    out = ["# Facts the compaction lost, restored",
           "",
           "Produced by `cft audit`, by replay against the whole history: each fact below was answered correctly "
           "from the whole history and wrongly from the compaction summary plus the later turns. "
           "It lists only what the audit confirmed; other things may also be missing."]
    if not lost:
        out += ["", "Nothing to restore: the audit confirmed no lost facts."]
    if verified:
        out += ["", "## Lost, fix verified (pinning the turn made the answer right on every replay)", ""]
        out += [line(it) for it in verified]
    if unverified:
        out += ["", "## Lost, fix not verified (pinning the turn did not make every replay right, or was not run)", ""]
        out += [line(it) for it in unverified]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cft audit",
        description="What did the compaction of this real session drop? No prepared question needed.",
    )
    parser.add_argument("--session", type=Path, help="Claude Code session .jsonl that holds a compaction")
    parser.add_argument("--latest", action="store_true",
                        help="use the most recently modified session under ~/.claude/projects (read only)")
    parser.add_argument("--history", type=Path, help="flattened JSONL, one {role, content} per line (other agents)")
    parser.add_argument("--summary-turn", type=int, help="1-based turn that holds the summary (with --history)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="context window of the agent after compaction, for view (a)")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--propose-effort", choices=("low", "high", "max"), default=None,
                        help="reasoning effort of the one proposal call (default: the API default, high)")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--require-free", action="store_true",
                        help="stop before every batch unless the public pricing page lists Savant as Free")
    parser.add_argument("--out", type=Path, default=None, help="folder for audit.json and calls.jsonl (resumable)")
    parser.add_argument("--restore-note", type=Path, default=None, metavar="FILE",
                        help="write a markdown note of the confirmed-lost facts to paste back into the session")
    parser.add_argument("--rescore", type=Path, default=None, metavar="FOLDER",
                        help="re-grade a saved audit folder with the strict matcher; no model calls")
    args = parser.parse_args(argv)
    if args.rescore:
        try:
            rescored = rescore(args.rescore)
            print(render(rescored, args.rescore))
            if args.restore_note:
                args.restore_note.write_text(restore_note(rescored))
        except (OSError, KeyError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        return 0
    if args.latest:
        if args.session or args.history:
            parser.error("--latest cannot be combined with --session or --history")
        try:
            args.session = latest_session()
        except AuditError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        print(f"--latest picked: {args.session}", flush=True)
    if bool(args.session) == bool(args.history):
        parser.error("give --session, --history or --latest")
    if args.history and args.summary_turn is None:
        parser.error("--history needs --summary-turn")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    def guard() -> None:
        if args.require_free and not savant_is_free():
            raise AuditError("Savant is not listed as Free on the pricing page; stopped before spending.")

    api.TIMEOUT = CLIENT_TIMEOUT
    out = args.out or Path("results") / f"audit-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    try:
        turns = load_claude_session(args.session) if args.session else load_history(args.history)
        if not turns:
            raise DiagnoseError("no turns found")
        estimate = token_estimate(history_text(turns))
        if estimate * ESTIMATE_SAFETY > SAVANT_WINDOW:
            raise AuditError(f"the history is about {estimate:,} tokens (estimate) and Savant's window "
                             f"is {SAVANT_WINDOW:,}; it cannot be replayed in one request.")
        print(f"auditing {len(turns)} turns, about {estimate:,} tokens...", flush=True)
        result = run_audit(turns, args.summary_turn, args.window, args.repeats, chat, out,
                           args.concurrency, args.max_tokens, guard, propose_effort=args.propose_effort)
    except (DiagnoseError, AuditError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(render(result, out))
    if args.restore_note:
        args.restore_note.write_text(restore_note(result))
        print(f"restore note written to {args.restore_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
