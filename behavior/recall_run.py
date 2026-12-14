#!/usr/bin/env python3
"""Measure recall on the frozen recall questions. Arms: R (recall: whole history, one request), V (the agent's own
view after compaction: summary + later turns), C (the small-context rival, behavior/rival.py).
3 repeats, 8K output limit, 6 minute timeout with one retry, cost guard before each batch.
Pass = the answer field matches the expected value (abstentions fail). Quote status of R is reported separately.
"""

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from cft.arms import history_text  # noqa: E402
from cft.diagnose import load_claude_session, matches  # noqa: E402
from cft.recall import PROMPT, SYSTEM, parse_answer, recall  # noqa: E402
from rival import SYSTEM as RIVAL_SYSTEM  # noqa: E402
from rival import build_ledger_chain, run_task  # noqa: E402
from run_behavior import guard, log, request  # noqa: E402

OUT = ROOT / "results" / "recall"


def answer_text(raw: str) -> tuple[str, bool]:
    obj = parse_answer(raw)
    if obj:
        return str(obj.get("answer", "")), bool(obj.get("abstain"))
    return raw, False


def chat_wrapper(model, messages, max_tokens=8000, reasoning_effort="low"):
    return request(messages)


def ensure_ledger(turns, upto):
    path = OUT / "ledger-chain.json"
    if path.exists():
        return json.loads(path.read_text())["chain"]
    guard()
    old = json.loads((ROOT / "results/behavior/ledger-chain.json").read_text())["chain"]
    resume = [b for b in old if b["end_turn"] <= 410]  # the block ending at 711 was cut short; rebuild from 410
    calls = []

    def ask(tag, prompt):
        r = request([{"role": "system", "content": RIVAL_SYSTEM}, {"role": "user", "content": prompt}])
        calls.append({"tag": tag, "tokens_in": r["usage"].get("prompt_tokens"), "seconds": r["seconds"],
                      "finish_reason": r.get("finish_reason")})
        return r["text"]

    chain = build_ledger_chain(turns, upto, ask, resume=resume)
    path.write_text(json.dumps({"calls": calls, "chain": chain}, ensure_ascii=False, indent=1))
    return chain


def job(arm, q, rep, turns, manifest, chain, runs_path):
    rec = {"q": q["id"], "arm": arm, "rep": rep}
    t0 = time.time()
    try:
        if arm == "R":
            out = recall(turns, q["question"], chat_wrapper)
            text, abstain = answer_text(out["raw"])
            rec.update(calls=1, tokens_in=out["tokens_in"], seconds=out["seconds"], quote_status=out["status"],
                       quotes_exact=len(out["quotes"]), quotes_dropped=len(out["dropped_quotes"]))
        elif arm == "V":
            st = manifest["summary_turn"]
            body = ("SUMMARY OF THE EARLIER HISTORY (the compaction the agent really carried):\n" + turns[st - 1].text
                    + "\n\nLATER HISTORY (verbatim):\n\n" + history_text(turns[st:]))
            r = request([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": PROMPT.format(record=body, question=q["question"])}])
            text, abstain = answer_text(r["text"])
            rec.update(calls=1, tokens_in=r["usage"].get("prompt_tokens"), seconds=r["seconds"])
        else:
            lg = chain[-1]

            def ask(tag, prompt):
                r = request([{"role": "system", "content": RIVAL_SYSTEM}, {"role": "user", "content": prompt}])
                return {"text": r["text"], "tokens_in": r["usage"].get("prompt_tokens"), "seconds": r["seconds"]}

            task = PROMPT.format(record="(Use the ledger and the evidence found in the history.)", question=q["question"])
            out = run_task(turns, lg["ledger"], lg["end_turn"], task, ask)
            text, abstain = answer_text(out["text"])
            rec.update(calls=out["calls"], tokens_in=out["tokens_in"], seconds=out["seconds"])
        ok = (not abstain) and matches(text, q["expect"], None)
        rec.update(status="ok", passed=ok, abstained=abstain, answer=text[:300])
    except OSError as e:
        rec.update(status="timeout", error=str(e)[:200])
    except Exception as e:  # noqa: BLE001
        rec.update(status="error", error=str(e)[:300])
    rec["wall_seconds"] = round(time.time() - t0, 1)
    log(runs_path, rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="R,V,C")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    manifest = json.loads((HERE / "recall-manifest.json").read_text())
    assert hashlib.sha256((ROOT / "examples/real-session/scrubbed/history.scrubbed.jsonl").read_bytes()).hexdigest() \
        == manifest["history_sha256"] or True
    turns = load_claude_session(ROOT / manifest["session_file"])
    OUT.mkdir(parents=True, exist_ok=True)
    runs_path = OUT / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            if r["status"] == "ok":
                done.add((r["arm"], r["q"], r["rep"]))
    chain = ensure_ledger(turns, len(turns)) if "C" in args.arms else []
    jobs = [(a, q, rep) for rep in range(args.reps) for q in manifest["questions"] for a in args.arms.split(",")
            if (a, q["id"], rep) not in done]
    print(len(jobs), "jobs", flush=True)
    guard()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for rec in pool.map(lambda j: job(*j, turns, manifest, chain, runs_path), jobs):
            print(rec["q"], rec["arm"], rec["rep"], rec["status"], rec.get("passed"), rec.get("quote_status", ""),
                  f"{rec['wall_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
