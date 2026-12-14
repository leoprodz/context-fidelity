#!/usr/bin/env python3
"""Measure the two short-context comparison arms: rolling summary and hybrid retrieval.

One process per history. Rolling summary: one chain of window-sized steps per repeat,
reused across the questions. Hybrid: BM25 + embedding ranks (from scripts/embed_rank.py)
fused with RRF. Every call goes to results/<out>/calls.jsonl; raw answers to raw/.

usage (key via scripts/with_key.sh):
  PYTHONPATH=src scripts/with_key.sh python3 scripts/run_arms2.py --name p6 \
    --history results/arms2/data/p6.jsonl --questions results/arms2/data/p6.questions.json \
    --ranks results/arms2/data/p6.ranks.json --out results/arms2 --arms rolling64,hybrid64
"""

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cft import api
from cft.api import DEFAULT_MAX_TOKENS, SAVANT, chat, savant_is_free
from cft.arms import compact_arm, hybrid_arm, hybrid_pick, pack_recent
from cft.diagnose import load_history, matches
from cft.evaluate import classify
from cft.probe import Probe
from cft.rolling import RollingSummarizer
from cft.scenario import Scenario

RETRY_PAUSE = 40
LOCAL = threading.local()
LOG_LOCK = threading.Lock()


class Logger:
    def __init__(self, path: Path, name: str):
        self.path, self.name = path, name

    def write(self, **fields):
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": self.name, **fields}
        with LOG_LOCK, self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_call(log: Logger):
    def sleeper(seconds):  # api retries 429/5xx; log it and wait the agreed 40 s
        log.write(kind="retry_wait", label=getattr(LOCAL, "label", None), seconds=RETRY_PAUSE)
        time.sleep(RETRY_PAUSE)

    api._sleep = sleeper

    def call(model, messages, max_tokens=DEFAULT_MAX_TOKENS, **kw):
        label = dict(getattr(LOCAL, "label", None) or {})
        for attempt in (1, 2, 3, 4):
            try:
                response = chat(model, messages, max_tokens=max_tokens, **kw)
                log.write(
                    kind="call", **label, attempt=attempt,
                    prompt_tokens=response["usage"].get("prompt_tokens"),
                    completion_tokens=response["usage"].get("completion_tokens"),
                    seconds=response["seconds"], finish_reason=response["finish_reason"],
                    empty=not response["text"].strip(),
                )
                return response
            except Exception as error:  # noqa: BLE001
                log.write(kind="call_error", **label, attempt=attempt, error=str(error)[:300])
                if attempt == 4:
                    raise
                time.sleep(RETRY_PAUSE)

    return call


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--history", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True, help='[{"qid","question","expect"}]')
    ap.add_argument("--ranks", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/arms2"))
    ap.add_argument("--arms", default="rolling64,hybrid64")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    if not savant_is_free():
        print("STOP: Savant text input is not listed as Free.", file=sys.stderr)
        return 1
    out = args.out / args.name
    (out / "raw").mkdir(parents=True, exist_ok=True)
    log = Logger(args.out / "calls.jsonl", args.name)
    call = make_call(log)
    turns = load_history(args.history)
    scenario = Scenario(id=args.name, family="user", source={}, turns=turns, constraints=[])
    questions = json.loads(args.questions.read_text())
    ranks = json.loads(args.ranks.read_text())["questions"] if args.ranks else {}
    arms = args.arms.split(",")
    window = 64_000
    older = turns[: len(turns) - len(pack_recent(turns, window))]
    log.write(kind="start", turns=len(turns), older_turns=len(older), arms=arms)

    cells: list[dict] = []
    cells_lock = threading.Lock()

    def answer(arm, q, repeat, messages, extra=None):
        LOCAL.label = {"arm": arm, "qid": q["qid"], "repeat": repeat, "role": "answer"}
        t0 = time.time()
        try:
            response = call(SAVANT, messages, max_tokens=DEFAULT_MAX_TOKENS)
            correct = matches(response["text"], q["expect"], None)
            cell = {
                "arm": arm, "qid": q["qid"], "repeat": repeat, "expect": q["expect"],
                "correct": correct, "outcome": classify(correct, response["text"], response["finish_reason"]),
                "prompt_tokens": response["usage"].get("prompt_tokens"),
                "seconds": response["seconds"], "text": response["text"], "error": None,
            }
        except Exception as error:  # noqa: BLE001
            cell = {"arm": arm, "qid": q["qid"], "repeat": repeat, "expect": q["expect"],
                    "correct": False, "outcome": "error", "error": str(error)[:300],
                    "seconds": round(time.time() - t0, 1)}
        cell.update(extra or {})
        (out / "raw" / f"{arm}-{q['qid']}-r{repeat}.json").write_text(
            json.dumps(cell, ensure_ascii=False, indent=1))
        with cells_lock:
            cells.append(cell)

    def rolling_task(repeat):
        summarizer = RollingSummarizer(
            call, SAVANT, window=window, piece_tokens=48_000, max_tokens=16_000,
            salt=f"{args.name}-r{repeat}", cache_dir=out / "chains" / f"r{repeat}",
        )
        LOCAL.label = {"arm": "rolling", "qid": "chain", "repeat": repeat, "role": "chain"}
        try:
            # compact_arm summarizes history_text(older) once; the chain is cached by text.
            for q in questions:
                probe = Probe(q["qid"], "arms2", "aggregation", q["question"], q["expect"], [])
                LOCAL.label = {"arm": "rolling", "qid": q["qid"], "repeat": repeat, "role": "chain"}
                messages = compact_arm(scenario, probe, summarizer, budget=window)
                (out / "chains" / f"r{repeat}-summary.txt").write_text(
                    messages[1]["content"].split("\n\nRECENT HISTORY", 1)[0])
                answer("rolling64", q, repeat, messages, {"chain_steps": summarizer.steps})
        except Exception as error:  # noqa: BLE001
            log.write(kind="chain_error", repeat=repeat, error=str(error)[:300])
            with cells_lock:
                for q in questions:
                    if not any(c["arm"] == "rolling64" and c["qid"] == q["qid"] and c["repeat"] == repeat for c in cells):
                        cells.append({"arm": "rolling64", "qid": q["qid"], "repeat": repeat, "expect": q["expect"],
                                      "correct": False, "outcome": "error", "error": "chain: " + str(error)[:300],
                                      "chain_steps": summarizer.steps})

    def hybrid_task(arm, budget, q, repeat):
        saved = out / "raw" / f"{arm}-{q['qid']}-r{repeat}.json"
        if saved.exists() and json.loads(saved.read_text())["outcome"] != "error":
            with cells_lock:  # finished before a restart: keep it
                cells.append(json.loads(saved.read_text()))
            return
        probe = Probe(q["qid"], "arms2", "aggregation", q["question"], q["expect"], [])
        ranked = ranks[q["question"]]["ranked"]
        picked = hybrid_pick(turns, q["question"], ranked, budget)
        answer(arm, q, repeat, hybrid_arm(scenario, probe, ranked, budget),
               {"picked_chunk_ids": [c.id for c in picked]})

    with ThreadPoolExecutor(args.workers) as pool:
        futures = []
        if "rolling64" in arms:
            futures += [pool.submit(rolling_task, r) for r in range(1, args.repeats + 1)]
        for arm, budget in (("hybrid64", 64_000), ("hybrid128", 128_000)):
            if arm in arms:
                futures += [pool.submit(hybrid_task, arm, budget, q, r)
                            for q in questions for r in range(1, args.repeats + 1)]
        for future in futures:
            future.result()
    (out / "results.json").write_text(json.dumps(cells, ensure_ascii=False, indent=1))
    for c in sorted(cells, key=lambda c: (c["arm"], c["qid"], c["repeat"])):
        print(c["arm"], c["qid"], c["repeat"], c["outcome"], c.get("prompt_tokens"), c.get("seconds"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
