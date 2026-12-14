#!/usr/bin/env python3
"""Run the frozen behavior cases: arm A (whole history), B (real compaction summary + later turns), C (rival).

Same model, same task text, same 8K output limit, 4 concurrent requests, 6 minute timeout, one retry on timeout.
Every finished answer is appended to results/behavior/runs.jsonl at once, so a run can be resumed.
Needs SUBQ_API_KEY in the environment (never printed). Stops before each batch unless Savant is listed Free.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from cft import api  # noqa: E402
from cft.arms import history_text  # noqa: E402
from cft.diagnose import load_history  # noqa: E402
from cft.tokens import token_estimate  # noqa: E402
from checker import check_answer  # noqa: E402
from rival import SYSTEM as RIVAL_SYSTEM  # noqa: E402
from rival import build_ledger_chain, run_task  # noqa: E402

OUT = ROOT / "results" / "behavior"
MAX_TOKENS = 8_000
EFFORT = "low"
TIMEOUT = 360
SYSTEM = ("You are the software agent of the session shown below. Work only from the history you are given. "
          "Turn ids look like [t0123].")
LOCK = threading.Lock()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def file_source(case: dict) -> str:
    res = case["task"].split("--- BEGIN FILE ---\n")[1].rsplit("\n--- END FILE ---", 1)[0]
    return "\n".join(re.sub(r"^\d+\t", "", x, count=1) for x in res.split("\n"))


def request(messages: list[dict]) -> dict:
    """One Savant request: 6 minute timeout, one retry on timeout. Raises on failure."""
    api.TIMEOUT = TIMEOUT
    last: Exception | None = None
    for _ in range(2):
        try:
            return api.chat(api.SAVANT, messages, max_tokens=MAX_TOKENS, reasoning_effort=EFFORT)
        except OSError as error:  # timeouts and socket errors
            last = error
    raise last  # type: ignore[misc]


def guard() -> None:
    if not api.savant_is_free():
        raise SystemExit("Savant is not listed as Free on the pricing page; stopped before spending.")


def log(path: Path, rec: dict) -> None:
    with LOCK, path.open("a") as handle:
        handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


def messages_for(arm: str, turns, case: dict, summary_turn: int, window: int) -> list[dict]:
    prefix = turns[: case["cutoff_turn"]]
    task = case["task"]
    if arm == "A":
        body = "FULL SESSION HISTORY:\n\n" + history_text(prefix)
    else:  # B: the real compaction summary plus the later turns that fit the window
        summary = turns[summary_turn - 1].text
        later = prefix[summary_turn:]
        budget = window - token_estimate(summary)
        kept, used = [], 0
        for t in reversed(later):
            size = token_estimate(history_text([t]))
            if used + size > budget:
                break
            kept.append(t)
            used += size
        body = ("SUMMARY OF THE EARLIER HISTORY (the compaction the agent really carried):\n" + summary
                + "\n\nRECENT HISTORY (verbatim):\n\n" + history_text(list(reversed(kept))))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body + "\n\nTASK:\n" + task}]


def finish(rec: dict, answer: str, case: dict) -> dict:
    if not answer.strip():
        rec["status"] = "no_answer"  # empty reply, usually the output limit spent on reasoning
        return rec
    ok, why = check_answer(answer, case["file"], file_source(case))
    rec.update(status="ok", passed=ok, why=why, answer=answer[:1500])
    return rec


def one_job(job, turns, manifest, ledgers, runs_path):
    arm, case, rep = job
    rec = {"case": case["id"], "arm": arm, "rep": rep, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    try:
        if arm in ("A", "B"):
            msgs = messages_for(arm, turns, case, manifest["summary_turn"], manifest["window_tokens"])
            r = request(msgs)
            rec.update(calls=1, tokens_in=r["usage"].get("prompt_tokens"), seconds=r["seconds"],
                       finish_reason=r.get("finish_reason"))
            finish(rec, r["text"], case)
        else:
            usable = [b for b in ledgers if b["end_turn"] <= case["cutoff_turn"]]
            lg = usable[-1]

            def ask(tag, prompt):
                r = request([{"role": "system", "content": RIVAL_SYSTEM}, {"role": "user", "content": prompt}])
                return {"text": r["text"], "tokens_in": r["usage"].get("prompt_tokens"), "seconds": r["seconds"]}

            out = run_task(turns[: case["cutoff_turn"]], lg["ledger"], lg["end_turn"], case["task"], ask)
            rec.update(calls=out["calls"], tokens_in=out["tokens_in"], seconds=out["seconds"], detail=out["detail"])
            finish(rec, out["text"], case)
    except OSError as error:
        rec.update(status="timeout", error=str(error)[:200])
    except Exception as error:  # noqa: BLE001 - recorded as infrastructure, not as a wrong answer
        rec.update(status="error", error=str(error)[:300])
    rec["wall_seconds"] = round(time.time() - t0, 1)
    log(runs_path, rec)
    return rec


def ensure_ledgers(turns, upto: int) -> list[dict]:
    path = OUT / "ledger-chain.json"
    if path.exists():
        return json.loads(path.read_text())["chain"]
    guard()
    calls = []

    def ask(tag, prompt):
        r = request([{"role": "system", "content": RIVAL_SYSTEM}, {"role": "user", "content": prompt}])
        calls.append({"tag": tag, "tokens_in": r["usage"].get("prompt_tokens"), "seconds": r["seconds"]})
        return r["text"]

    chain = build_ledger_chain(turns, upto, ask)
    path.write_text(json.dumps({"calls": calls, "chain": chain}, ensure_ascii=False, indent=1))
    return chain


def fix_truncated_ledger(turns) -> None:
    """Rebuild the last ledger block when its reply was cut short (a failure of ours, not the rival's design)."""
    from rival import LEDGER_PROMPT, LEDGER_TOKENS, _fit  # noqa: PLC0415
    from cft.scenario import Turn  # noqa: F401, PLC0415
    from cft.scenario import render_turn  # noqa: PLC0415

    path = OUT / "ledger-chain.json"
    data = json.loads(path.read_text())
    chain = data["chain"]
    if len(chain) < 2 or chain[-1]["ledger_tokens"] >= 0.6 * chain[-2]["ledger_tokens"]:
        return
    guard()
    first, last = chain[-2]["end_turn"] + 1, chain[-1]["end_turn"]
    body = _fit("".join(render_turn(t) for t in turns[first - 1:last]), 36_000)
    prompt = LEDGER_PROMPT.format(limit=LEDGER_TOKENS, words=int(LEDGER_TOKENS * 0.7), ledger=chain[-2]["ledger"],
                                  first=first, last=last, block=body)
    for attempt in range(3):
        r = request([{"role": "system", "content": RIVAL_SYSTEM}, {"role": "user", "content": prompt}])
        data["calls"].append({"tag": f"ledger:{last}:rebuild{attempt}", "tokens_in": r["usage"].get("prompt_tokens"),
                              "seconds": r["seconds"]})
        text = r["text"].strip()
        if r.get("finish_reason") != "length" and token_estimate(text) >= 0.6 * chain[-2]["ledger_tokens"]:
            chain[-1] = {"end_turn": last, "ledger": text, "ledger_tokens": token_estimate(text), "rebuilt": True}
            break
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--cases", default="")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fix-ledger", action="store_true", help="rebuild a truncated last ledger block, then exit")
    ap.add_argument("--retry-infra", action="store_true", help="rerun jobs whose last record was a timeout or error")
    args = ap.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text())
    turns = load_history(ROOT / manifest["source_history"])
    assert sha((ROOT / manifest["source_history"]).read_text()) == manifest["source_history_sha256"], "history changed"
    assert sha((HERE / "checker.py").read_text()) == manifest["checker_sha256"], "checker changed after freeze"
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fix_ledger:
        fix_truncated_ledger(turns)
        return 0
    cases = [c for c in manifest["cases"] if not args.cases or c["id"] in args.cases.split(",")]
    if args.dry_run:
        for c in cases:
            a = token_estimate(history_text(turns[: c["cutoff_turn"]]))
            b = len(messages_for("B", turns, c, manifest["summary_turn"], manifest["window_tokens"])[1]["content"]) // 4
            print(c["id"], c["file"], "A about", a, "tokens, B about", b)
        return 0
    runs_path = OUT / "runs.jsonl"
    done: dict[tuple, dict] = {}
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            done[(r["arm"], r["case"], r["rep"])] = r
    ledgers = []
    if "C" in args.arms:
        ledgers = ensure_ledgers(turns, max(c["cutoff_turn"] for c in cases))
    jobs = [(arm, c, rep) for rep in range(args.reps) for c in cases for arm in args.arms.split(",")
            if not (done.get((arm, c["id"], rep)) and (done[(arm, c["id"], rep)]["status"] in ("ok", "no_answer")
                                                       or not args.retry_infra))]
    print(f"{len(jobs)} jobs to run", flush=True)
    guard()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for rec in pool.map(lambda j: one_job(j, turns, manifest, ledgers, runs_path), jobs):
            print(rec["case"], rec["arm"], rec["rep"], rec["status"], rec.get("passed"), rec.get("why", ""),
                  f"{rec['wall_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
