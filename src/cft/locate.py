"""Locate which turns of an agent history an answer depends on, then prove a fix.

`diagnose` says whether a short memory policy loses context. `locate` says WHERE.
Only a model that holds the whole history in one request can run "everything except
this piece" as a controlled experiment, so that is the experiment:

1. Gate: the full history must answer correctly (otherwise there is nothing to locate).
2. Ablation search: remove one segment, replay the rest in one request, see whether the
   answer breaks. A failure is confirmed with a second run before it is trusted. Load-bearing
   segments are split in two and tested again, breadth first, down to single turns. This is
   delta debugging (Zeller and Hildebrandt, "Simplifying and Isolating Failure-Inducing
   Input", IEEE TSE 2002) with whole-request replay as the test.
3. Classify: PINPOINT (few load-bearing turns), SPREAD (most segments matter) or NONE.
4. Cross-check against the short policy by set arithmetic (no model involved).
5. Repair: short-policy context plus the pinned turns verbatim, replayed; plus one
   sufficiency check with only the pins and the question.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import api
from .api import DEFAULT_MAX_TOKENS, SAVANT, chat, savant_is_free
from .arms import chunk_turns, compact_arm, full_arm, history_text, pack_recent, rag_arm, rag_pick
from .diagnose import (
    ESTIMATE_SAFETY,
    SAVANT_WINDOW,
    VERDICT_MODEL,
    DiagnoseError,
    load_history,
    matches,
    with_retry,
)
from .probe import Probe
from .scenario import Scenario, Turn, render_turn
from .summary import make_summarizer
from .tokens import token_estimate

CLIENT_TIMEOUT = 420  # seconds; one retry on a timeout
SPREAD_ABOVE = 0.5  # more than half of the segments load-bearing means SPREAD
PINS_MAX_SHARE = 0.5  # pins may use at most this share of the window


class LocateError(Exception):
    pass


def split_segments(turns: list[Turn], count: int) -> list[tuple[int, int]]:
    """Contiguous [lo, hi) index ranges of roughly equal token size (empty ones dropped)."""
    sizes = [token_estimate(render_turn(t)) for t in turns]
    total = sum(sizes) or 1
    groups: dict[int, list[int]] = {}
    done = 0
    for i, size in enumerate(sizes):
        groups.setdefault(min(count - 1, int((done + size / 2) / total * count)), []).append(i)
        done += size
    return [(g[0], g[-1] + 1) for _, g in sorted(groups.items())]


def excerpt(turn: Turn) -> str:
    return " ".join(turn.text.split())[:160]


class Lab:
    """Runs and logs every model call. Cached calls (a resumed run) are free."""

    def __init__(self, turns, question, expect, expect_regex, call, out, max_tokens, concurrency, guard):
        self.turns, self.question = turns, question
        self.expect, self.expect_regex = expect, expect_regex
        self.probe = Probe("q", "locate", "aggregation", question, expect or "", [])
        self.call = with_retry(call)
        self.max_tokens, self.guard = max_tokens, guard
        self.pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
        self.lock = threading.Lock()
        self.calls = self.tokens_in = 0
        self.cache: dict[str, dict] = {}
        self._summaries: dict[str, dict] = {}
        self.log_path = out / "calls.jsonl"
        out.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha256(
            json.dumps([history_text(turns), question, expect, expect_regex]).encode()
        ).hexdigest()[:16]
        if self.log_path.exists():
            lines = [json.loads(x) for x in self.log_path.read_text().splitlines() if x.strip()]
            if not lines or lines[0].get("fingerprint") != fingerprint:
                raise LocateError(f"{self.log_path} belongs to a different run; use a new --out")
            self.cache = {r["key"]: r for r in lines[1:] if r.get("pass") is not None}
        else:
            self.log_path.write_text(json.dumps({"kind": "header", "fingerprint": fingerprint}) + "\n")

    def map(self, fn, items):
        if items:
            self.guard()
        return list(self.pool.map(fn, items))

    def _invoke(self, messages):
        for attempt in (0, 1):
            try:
                return self.call(SAVANT, messages, max_tokens=self.max_tokens)
            except OSError as error:  # client timeout: one retry
                if attempt or not (isinstance(error, TimeoutError) or "timed out" in str(error)):
                    raise

    def ask(self, key: str, kind: str, messages: list[dict], removed=None) -> dict:
        """One request. removed is the 1-based [first, last] turn range taken out, if any."""
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        rec = {"key": key, "kind": kind, "removed": removed}
        try:
            response = self._invoke(messages)
            answer = response["text"]
            rec.update(
                answer=answer,
                **{"pass": matches(answer, self.expect, self.expect_regex)},
                tokens_in=response["usage"].get("prompt_tokens"),
                seconds=response["seconds"],
            )
        except Exception as error:  # noqa: BLE001 - recorded, never crashes the search
            rec.update(answer="", error=str(error)[:300], seconds=0.0, **{"pass": None})
        with self.lock:
            self.calls += 1
            self.tokens_in += rec.get("tokens_in") or 0
            if rec["pass"] is not None:
                self.cache[key] = rec
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def full_messages(self, turns: list[Turn]) -> list[dict]:
        scenario = Scenario(id="locate", family="user", source={}, turns=turns, constraints=[])
        return full_arm(scenario, self.probe)

    def scenario(self, turns: list[Turn]) -> Scenario:
        return Scenario(id="locate", family="user", source={}, turns=turns, constraints=[])

    def summarizer(self) -> Callable[[str], str]:
        def summ_call(model, messages, max_tokens=0, **_):
            key = "summary:" + hashlib.sha256(messages[-1]["content"].encode()).hexdigest()[:12]
            # a summary is not a pass/fail answer: cached in memory for this run only
            if key not in self._summaries:
                self._summaries[key] = self._invoke(messages)
                with self.lock:
                    self.calls += 1
                    self.tokens_in += self._summaries[key]["usage"].get("prompt_tokens") or 0
            return self._summaries[key]

        return make_summarizer(summ_call, SAVANT, self.max_tokens)


def run_gate(lab: Lab, repeats: int) -> dict:
    msgs = lab.full_messages(lab.turns)
    runs = lab.map(lambda i: lab.ask(f"gate:{i}", "gate", msgs), range(repeats))
    errors = [r["error"] for r in runs if r["pass"] is None]
    if errors:
        raise LocateError(f"{len(errors)} gate call(s) failed, first: {errors[0][:200]}")
    return {"passes": sum(r["pass"] for r in runs), "repeats": repeats, "runs": runs}


def search(lab: Lab, segments: int, max_calls: int) -> dict:
    """Breadth-first ablation search. Returns nodes and the number of search calls spent."""
    nodes: list[dict] = []
    spent = 0
    level = [{"lo": lo, "hi": hi, "parent": None} for lo, hi in split_segments(lab.turns, segments)]
    depth = 0
    while level:
        room = max(0, max_calls - spent)
        first, skipped = level[:room], level[room:]
        spent += len(first)

        def ablate(node, run):
            kept = lab.turns[: node["lo"]] + lab.turns[node["hi"] :]
            key = f"ablate:{node['lo']}-{node['hi']}:{run}"
            return lab.ask(key, "ablate" if run == 1 else "confirm", lab.full_messages(kept),
                           [node["lo"] + 1, node["hi"]])

        runs1 = lab.map(lambda n: ablate(n, 1), first)
        failed = [n for n, r in zip(first, runs1, strict=True) if r["pass"] is False]
        room = max(0, max_calls - spent)
        confirm = failed[:room]
        spent += len(confirm)
        runs2 = dict(zip(map(id, confirm), lab.map(lambda n: ablate(n, 2), confirm), strict=True))
        for node, r1 in zip(first, runs1, strict=True):
            r2 = runs2.get(id(node))
            if r1["pass"] is None:
                status = "error"
            elif r1["pass"]:
                status = "needed-not"
            elif r2 is None:
                status = "unconfirmed"
            elif r2["pass"] is None:
                status = "error"
            else:
                status = "unstable" if r2["pass"] else "load-bearing"
            node.update(status=status, level=depth, answers=[r1["answer"][:80]] + ([r2["answer"][:80]] if r2 else []))
            nodes.append(node)
        for node in skipped:
            node.update(status="untested", level=depth, answers=[])
            nodes.append(node)
        node_ids = {id(n): i for i, n in enumerate(nodes)}
        if depth == 0:
            hit = [n for n in first if n["status"] == "load-bearing"]
            if len(hit) > SPREAD_ABOVE * len(level):
                break  # SPREAD: splitting further cannot give a small pin list
        level = []
        for node in first:
            if node["status"] == "load-bearing" and node["hi"] - node["lo"] > 1:
                mid = (node["lo"] + node["hi"]) // 2
                for lo, hi in ((node["lo"], mid), (mid, node["hi"])):
                    level.append({"lo": lo, "hi": hi, "parent": node_ids[id(node)]})
        depth += 1
    return {"nodes": nodes, "spent": spent}


def resolve(nodes: list[dict]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(pins, unresolved) as [lo, hi) ranges: the smallest load-bearing ranges found."""
    kids: dict[int, list[dict]] = {}
    for node in nodes:
        if node["parent"] is not None:
            kids.setdefault(node["parent"], []).append(node)
    pins: list[tuple[int, int]] = []
    unresolved: list[tuple[int, int]] = []

    def walk(index: int) -> None:
        node = nodes[index]
        span = (node["lo"], node["hi"])
        children = kids.get(index, [])
        hits = [c for c in children if c["status"] == "load-bearing"]
        if span[1] - span[0] == 1:
            pins.append(span)
        elif not children:
            unresolved.append(span)  # budget ran out before it was split
        elif hits:
            for child in hits:
                walk(nodes.index(child))
        elif all(c["status"] in ("needed-not", "unstable") for c in children):
            pins.append(span)  # no half is load-bearing alone: keep the block whole
        else:
            unresolved.append(span)

    for index, node in enumerate(nodes):
        if node["parent"] is None and node["status"] == "load-bearing":
            walk(index)
    return pins, unresolved


# ---------- short policies ----------


def _pinned_text(pins: list[Turn]) -> str:
    return "PINNED TURNS (verbatim, always kept):\n\n" + history_text(pins) + "\n"


def policy_messages(lab: Lab, policy: str, window: int, pins: list[Turn], summarize) -> list[dict]:
    pin_ids = {t.id for t in pins}
    pool = [t for t in lab.turns if t.id not in pin_ids]
    budget = window - token_estimate(_pinned_text(pins)) if pins else window
    scenario = lab.scenario(pool)
    if policy == "retrieval":
        messages = rag_arm(scenario, lab.probe, budget)
    else:
        messages = compact_arm(scenario, lab.probe, summarize, budget)
    if pins:
        messages[1]["content"] = _pinned_text(pins) + messages[1]["content"]
    return messages


def cross_check(lab: Lab, policy: str, window: int, pins: list[Turn]) -> dict:
    """Which pinned turns (1-based indexes) the short policy keeps verbatim at the window.

    Set arithmetic over the same selection code the arms use; no model is asked.
    """
    at = {t.id: i for i, t in enumerate(lab.turns, 1)}
    if policy == "retrieval":
        chosen = {c.id for c in rag_pick(lab.turns, lab.question, window)}
        total: dict[str, int] = {}
        for c in chunk_turns(lab.turns):
            total[c.turn_id] = total.get(c.turn_id, 0) + 1
        got = {t.id: sum(1 for c in chosen if c.startswith(t.id + "#")) for t in pins}
        kept = [at[t.id] for t in pins if got[t.id] == total.get(t.id)]
        partly = [at[t.id] for t in pins if 0 < got[t.id] < total.get(t.id, 0)]
        missed = [at[t.id] for t in pins if got[t.id] == 0]
        return {"kept": kept, "partly": partly, "missed": missed}
    recent = {t.id for t in pack_recent(lab.turns, window)}
    return {"kept": [at[t.id] for t in pins if t.id in recent], "partly": [],
            "missed": [at[t.id] for t in pins if t.id not in recent]}


def repair(lab: Lab, policy: str, window: int, pins: list[Turn], repeats: int, summarize) -> dict:
    check = cross_check(lab, policy, window, pins)
    out: dict = {"policy": policy, "window": window, **check}
    for name, group in (("before", []), ("after", pins)):
        messages = policy_messages(lab, policy, window, group, summarize)
        runs = lab.map(lambda i, m=messages, n=name: lab.ask(f"{policy}:{n}:{i}", n, m), range(repeats))
        out[name] = {"passes": sum(bool(r["pass"]) for r in runs), "repeats": repeats,
                     "errors": sum(r["pass"] is None for r in runs),
                     "answers": [" ".join(r["answer"].split())[:60] for r in runs]}
        if name == "before" and out["before"]["passes"] == repeats:
            out["after"] = None  # the policy already passes: nothing to repair
            break
    return out


# ---------- the whole run ----------


def run_locate(turns, question, expect, expect_regex, window, policy, repeats, max_calls, segments,
               call, out, concurrency=3, max_tokens=DEFAULT_MAX_TOKENS, guard=lambda: None) -> dict:
    started = time.time()
    lab = Lab(turns, question, expect, expect_regex, call, out, max_tokens, concurrency, guard)
    result: dict = {"question": question, "expect": expect, "expect_regex": expect_regex,
                    "window": window, "repeats": repeats, "turns": len(turns),
                    "estimated_tokens": token_estimate(history_text(turns)), "max_calls": max_calls}
    gate = run_gate(lab, repeats)
    result["gate"] = {"passes": gate["passes"], "repeats": repeats}
    if gate["passes"] < repeats:
        result["classification"] = "NOT A MEMORY PROBLEM"
        return _finish(result, lab, started)
    found = search(lab, segments, max_calls)
    nodes = found["nodes"]
    top = [n for n in nodes if n["parent"] is None]
    hits = [n for n in top if n["status"] == "load-bearing"]
    pins, unresolved = resolve(nodes) if len(hits) <= SPREAD_ABOVE * len(top) else ([], [])
    if not hits:
        kind = "NONE"
    elif len(hits) > SPREAD_ABOVE * len(top):
        kind = "SPREAD"
    else:
        kind = "PINPOINT"
    result.update(
        classification=kind,
        search={"segments": len(top), "load_bearing_segments": len(hits), "calls": found["spent"],
                "exhausted": any(n["status"] in ("untested", "unconfirmed") for n in nodes) or bool(unresolved),
                "nodes": [{k: n[k] for k in ("lo", "hi", "level", "status", "answers")} for n in nodes]},
        unstable=[[n["lo"] + 1, n["hi"]] for n in nodes if n["status"] == "unstable"],
        errors=[[n["lo"] + 1, n["hi"]] for n in nodes if n["status"] == "error"],
        unresolved=[[lo + 1, hi] for lo, hi in unresolved],
        spread_fraction=len(hits) / len(top) if top else 0.0,
    )
    if kind != "PINPOINT":
        return _finish(result, lab, started)
    pin_turns = [t for lo, hi in pins for t in turns[lo:hi]]
    result["pins"] = [{"index": turns.index(t) + 1, "id": t.id, "role": t.role,
                       "tokens": token_estimate(render_turn(t)), "excerpt": excerpt(t)} for t in pin_turns]
    if not pin_turns:
        result["repair_skipped"] = "the search ran out of budget before it reached single turns; raise --max-calls"
        return _finish(result, lab, started)
    pin_tokens = token_estimate(_pinned_text(pin_turns))
    result["pin_tokens"] = pin_tokens
    if pin_tokens > PINS_MAX_SHARE * window:
        result["repair_skipped"] = f"the pins use {pin_tokens:,} tokens, over half of the {window:,} window"
        return _finish(result, lab, started)
    suff = lab.ask("sufficiency", "sufficiency", lab.full_messages(pin_turns))
    result["sufficiency"] = {"pass": suff["pass"], "answer": " ".join(suff["answer"].split())[:80]}
    summarize = lab.summarizer()
    policies = ("retrieval", "compaction") if policy == "both" else (policy,)
    result["policies"] = []
    for name in policies:
        try:
            result["policies"].append(repair(lab, name, window, pin_turns, repeats, summarize))
        except Exception as error:  # noqa: BLE001
            result["policies"].append({"policy": name, "error": str(error)[:300]})
    return _finish(result, lab, started)


def _finish(result: dict, lab: Lab, started: float) -> dict:
    result["totals"] = {"model_calls": lab.calls, "tokens_in": lab.tokens_in,
                        "seconds": round(time.time() - started, 1)}
    return result


# ---------- output ----------


def render(result: dict, window: int, out: Path) -> str:
    lines = [f"{result['turns']} turns, about {result['estimated_tokens']:,} tokens. "
             f"Window {window:,}. Question: {result['question'][:90]}"]
    g = result["gate"]
    lines.append(f"Check: with the whole history the model answers correctly {g['passes']}/{g['repeats']}.")
    kind = result["classification"]
    if kind == "NOT A MEMORY PROBLEM":
        lines.append(VERDICT_MODEL)
        lines.append("Nothing to locate.")
        return "\n".join(lines)
    s = result["search"]
    lines.append(f"Search: removed each of {s['segments']} segments in turn; "
                 f"{s['load_bearing_segments']} broke the answer. {s['calls']} of {result['max_calls']} "
                 f"calls used{' (budget ran out)' if s['exhausted'] else ''}.")
    for key, label in (("unstable", "unstable (failed once, not again; not trusted)"),
                       ("errors", "errored (no answer)"), ("unresolved", "only narrowed to a range")):
        if result.get(key):
            lines.append(f"  {label}: turns " + ", ".join(f"{a}-{b}" for a, b in result[key]))
    pins = result.get("pins", [])
    if kind == "SPREAD":
        lines.append(f"RESULT: SPREAD. {s['load_bearing_segments']} of {s['segments']} segments "
                     f"({result['spread_fraction']:.0%}) are load-bearing.")
        lines.append("This question needs the whole history. No small pin list exists; "
                     "a short memory policy will not hold it.")
    elif kind == "NONE":
        lines.append("RESULT: NO SINGLE PIECE. Removing any one segment leaves the answer correct, "
                     "so the evidence is repeated in several places or does not come from the history.")
        lines.append("Nothing to pin.")
    else:
        lines.append(f"RESULT: PINPOINT. The answer depends on {len(pins)} turn(s):" if pins else
                     "RESULT: PINPOINT (narrowed only). The answer depends on something inside the range above.")
        for p in pins:
            lines.append(f"  turn {p['index']} ({p['role']}, {p['tokens']} tokens): \"{p['excerpt']}\"")
        if "repair_skipped" in result:
            lines.append(f"Repair skipped: {result['repair_skipped']}.")
        else:
            lines.append(f"Pins alone plus the question: "
                         f"{'correct' if result['sufficiency']['pass'] else 'NOT enough'}.")
        for p in result.get("policies", []):
            lines.append(_policy_line(p, window))
    if kind == "PINPOINT" and pins and "repair_skipped" not in result:
        lines.append("")
        lines.append("PIN THESE TURNS: " + ", ".join(str(p["index"]) for p in pins))
        lines.extend(f"  {p['index']} ({p['role']}): \"{p['excerpt']}\"" for p in pins)
    t = result["totals"]
    lines.append(f"{t['model_calls']} model calls, {t['tokens_in']:,} input tokens, {t['seconds']:.0f} s. "
                 f"Log and result.json in {out}")
    return "\n".join(lines)


def _policy_line(p: dict, window: int) -> str:
    name = p["policy"].capitalize()
    if "error" in p:
        return f"{name}: error, {p['error'][:100]}"
    n = len(p["kept"]) + len(p["partly"]) + len(p["missed"])
    verb = "selected" if p["policy"] == "retrieval" else "kept verbatim"
    seen = len(p["kept"]) + len(p["partly"])
    text = f"{name} at {window:,}: {verb} {seen} of {n} load-bearing turn(s)"
    if p["missed"]:
        text += "; missed " + ", ".join(map(str, p["missed"]))
    b, a = p["before"], p["after"]
    text += f". Before the fix {b['passes']}/{b['repeats']}"
    if a is None:
        return text + " (already passes; nothing to repair)."
    if a["passes"] == a["repeats"]:
        return text + f", with the pins FIX VERIFIED {a['passes']}/{a['repeats']}."
    return text + f", with the pins FIX NOT VERIFIED {a['passes']}/{a['repeats']} (answers: {'; '.join(a['answers'])})."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cft locate",
        description="Find which turns of your agent history an answer depends on, then prove a fix.",
    )
    parser.add_argument("--history", type=Path, required=True, help="JSONL, one {role, content} per line")
    parser.add_argument("--question", required=True)
    parser.add_argument("--expect", help="known right answer (normalized substring or number)")
    parser.add_argument("--expect-regex", help="regex the right answer must match")
    parser.add_argument("--window", type=int, default=64_000)
    parser.add_argument("--policy", choices=("retrieval", "compaction", "both"), default="both")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-calls", type=int, default=60, help="budget for search calls (confirmations count)")
    parser.add_argument("--segments", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--require-free", action="store_true",
                        help="stop before every batch unless the public pricing page lists Savant as Free")
    parser.add_argument("--out", type=Path, default=None, help="folder for calls.jsonl and result.json (resumable)")
    args = parser.parse_args(argv)
    if args.expect is None and args.expect_regex is None:
        parser.error("give --expect or --expect-regex")
    if args.segments < 2 or args.repeats < 1 or args.max_calls < 1:
        parser.error("--segments must be >= 2, --repeats and --max-calls >= 1")

    def guard() -> None:
        if args.require_free and not savant_is_free():
            raise LocateError("Savant is not listed as Free on the pricing page; stopped before spending.")

    api.TIMEOUT = CLIENT_TIMEOUT
    out = args.out or Path("results") / f"locate-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"
    try:
        turns = load_history(args.history)
        if not turns:
            raise DiagnoseError(f"{args.history}: no turns found")
        estimate = token_estimate(history_text(turns))
        if estimate * ESTIMATE_SAFETY > SAVANT_WINDOW:
            raise LocateError(f"the history is about {estimate:,} tokens (estimate) and Savant's window "
                              f"is {SAVANT_WINDOW:,}; it cannot be replayed in one request.")
        print(f"locating over {len(turns)} turns, about {estimate:,} tokens...", flush=True)
        result = run_locate(turns, args.question, args.expect, args.expect_regex, args.window,
                            args.policy, args.repeats, args.max_calls, args.segments, chat, out,
                            args.concurrency, args.max_tokens, guard)
    except (DiagnoseError, LocateError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(render(result, args.window, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
