"""The strongest small-context rival we could build: Savant, at most 64K tokens per call.

Preparation (no questions known): the history is read in order in blocks of about 24K tokens; after each block
the model rewrites a structured ledger of at most about 8K tokens (decisions, constraints, exceptions,
revocations, scope, evidence turn ids). The original text stays on disk and is indexed with BM25. Embeddings are
NOT used: this repo has no embedding model in its stdlib core, so the rival runs without them (stated in the README).
Per task (at most 8 calls; we use 3):
  call 1  ledger + latest turns + task  -> up to 4 distinct BM25 queries, literal strings, optional Python
  code    BM25 per query, reciprocal-rank fusion, two neighbour turns, literal search, Python over the whole
          history (turns before the cutoff only), and the turns cited by id in the ledger
  call 2  look for contradictions or later decisions that override the first findings -> more queries
  code    same retrieval for those queries
  call 3  produce the answer.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from cft.arms import bm25_rank, chunk_turns, rrf_fuse  # noqa: E402
from cft.scenario import Turn, render_turn  # noqa: E402
from cft.tokens import token_estimate  # noqa: E402

CALL_LIMIT = 64_000
BLOCK_TOKENS = 24_000
LEDGER_TOKENS = 8_000
SYSTEM = ("You are a careful software agent. You work only from the material you are given. "
          "Turn ids look like [t0123].")

LEDGER_PROMPT = """You keep a LEDGER of a long agent session while reading it in order. You do not know what
will be asked later, so keep everything that could govern later work. Structure the ledger with these headings:
DECISIONS, CONSTRAINTS (user rules, quoted), EXCEPTIONS AND INTERPRETATIONS (how rules were read), REVOKED OR
SUPERSEDED, SCOPE, STATE (what is done, what is next), EVIDENCE (turn ids that support each item).
Hard limit: about {limit} tokens (roughly {words} words). Compress older detail before dropping a rule.
Output only the new ledger.

CURRENT LEDGER:
{ledger}

NEW BLOCK OF THE SESSION (turns {first} to {last}):
{block}"""

PLAN_PROMPT = """LEDGER OF THE SESSION SO FAR (written without knowing this task):
{ledger}

LATEST TURNS (verbatim):
{tail}

TASK TO BE DONE NEXT:
{task}

You may search the full history of this session (turns before the task). Do not answer yet. Reply with one JSON
object: {{"queries": [up to 4 distinct keyword queries for a BM25 index over the history],
"literals": [up to 4 exact strings to find literally], "python": "optional Python that reads the list `history`
(each item has id, role, text) and prints what you need, or empty"}}."""

CONTRA_PROMPT = """LEDGER:
{ledger}

TASK:
{task}

WHAT THE FIRST SEARCH FOUND:
{found}

Look for contradictions: a later decision, exception or interpretation that overrides what you have seen, or a
rule the task depends on that you have not found yet. Reply with one JSON object:
{{"queries": [up to 4 distinct keyword queries], "literals": [up to 4 exact strings], "python": ""}}."""

ANSWER_PROMPT = """LEDGER:
{ledger}

EVIDENCE FOUND IN THE FULL HISTORY (turn ids in brackets):
{found}

LATEST TURNS (verbatim):
{tail}

TASK:
{task}"""


def _json_obj(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return {}


def _fit(text: str, tokens: int) -> str:
    """Cut text so token_estimate stays under the limit (keeps the start)."""
    while token_estimate(text) > tokens:
        text = text[: int(len(text) * 0.9)]
    return text


Chat = Callable[..., dict]


def build_ledger_chain(turns: list[Turn], upto: int, ask: Callable[[str, str], str],
                       resume: list[dict] | None = None) -> list[dict]:
    """Blocks of ~24K tokens in order; returns [{end_turn, ledger}] after each block. ask(tag, prompt) -> text.
    `resume` continues from a chain already built (its blocks are kept)."""
    chain, ledger, block, size, first = list(resume or []), "(empty)", [], 0, 1
    if chain:
        ledger, first = chain[-1]["ledger"], chain[-1]["end_turn"] + 1
    for n, turn in enumerate(turns[:upto], 1):
        if n < first:
            continue
        piece = render_turn(turn)
        block.append(piece)
        size += token_estimate(piece)
        if size >= BLOCK_TOKENS or n == upto:
            body = _fit("".join(block), 36_000)
            prompt = LEDGER_PROMPT.format(limit=LEDGER_TOKENS, words=int(LEDGER_TOKENS * 0.7), ledger=ledger,
                                          first=first, last=n, block=body)
            new = ask(f"ledger:{n}", prompt).strip()
            if token_estimate(new) > LEDGER_TOKENS * 1.15:
                new = ask(f"ledger:{n}:compress", "Compress this ledger to about 6,000 tokens, keeping every rule, "
                          "exception, decision and turn id. Output only the ledger.\n\n" + new).strip()
            ledger = new or ledger
            chain.append({"end_turn": n, "ledger": ledger, "ledger_tokens": token_estimate(ledger)})
            block, size, first = [], 0, n + 1
    return chain


def _retrieve(prefix: list[Turn], chunks, queries: list[str], literals: list[str], python: str) -> tuple[str, dict]:
    by_turn = {t.id: i for i, t in enumerate(prefix)}
    rankings = [[c.id for c in bm25_rank(chunks, q)[:6]] for q in queries[:4] if q.strip()]
    cid_turn = {c.id: c.turn_id for c in chunks}
    ids = rrf_fuse(rankings)[:8] if rankings else []
    picked: list[str] = []
    for cid in ids:
        picked.append(cid_turn[cid])
    for lit in literals[:4]:
        if lit.strip():
            picked += [t.id for t in prefix if lit in t.text][:6]
    wanted: list[str] = []
    for tid in picked:
        i = by_turn[tid]
        for j in (i - 1, i, i + 1):  # the hit and its two neighbours
            if 0 <= j < len(prefix) and prefix[j].id not in wanted:
                wanted.append(prefix[j].id)
    out = []
    for tid in wanted[:24]:
        out.append(_fit(render_turn(prefix[by_turn[tid]]), 2500))
    py_out = ""
    if python.strip():
        with tempfile.TemporaryDirectory() as d:
            data = Path(d) / "history.json"
            data.write_text(json.dumps([{"id": t.id, "role": t.role, "text": t.text} for t in prefix]))
            code = f"import json\nhistory=json.load(open({str(data)!r}))\n" + python
            try:
                r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=20, cwd=d)
                py_out = (r.stdout + r.stderr)[:3000]
            except subprocess.TimeoutExpired:
                py_out = "(python timed out)"
    text = "\n".join(out)
    if py_out:
        text += "\n\nPYTHON OUTPUT:\n" + py_out
    return text, {"queries": queries[:4], "literals": literals[:4], "turns": len(wanted), "python": bool(python.strip())}


def run_task(prefix: list[Turn], ledger: str, ledger_end: int, task: str, ask: Callable[[str, str], dict]) -> dict:
    """ask(tag, prompt) -> {"text","tokens_in","seconds"}; raises on infrastructure errors."""
    chunks = chunk_turns(prefix)
    tail = _fit("".join(render_turn(t) for t in prefix[ledger_end:][-12:]), 9000)
    calls, tokens, seconds, detail = 0, 0, 0.0, []

    def go(tag: str, prompt: str) -> str:
        nonlocal calls, tokens, seconds
        prompt = _fit(prompt, CALL_LIMIT - 4000)
        r = ask(tag, prompt)
        calls += 1
        tokens += r.get("tokens_in") or 0
        seconds += r.get("seconds") or 0.0
        return r["text"]

    plan = _json_obj(go("plan", PLAN_PROMPT.format(ledger=ledger, tail=tail, task=task)))
    found1, d1 = _retrieve(prefix, chunks, plan.get("queries") or [], plan.get("literals") or [], plan.get("python") or "")
    found1 = _fit(found1, 24_000)
    contra = _json_obj(go("contradictions", CONTRA_PROMPT.format(ledger=ledger, task=task[:6000], found=found1[:12000])))
    found2, d2 = _retrieve(prefix, chunks, contra.get("queries") or [], contra.get("literals") or [], contra.get("python") or "")
    found = _fit(found1 + "\n\nSECOND SEARCH (contradictions and later decisions):\n" + found2, 30_000)
    answer = go("answer", ANSWER_PROMPT.format(ledger=ledger, found=found, tail=tail, task=task))
    detail = [d1, d2]
    return {"text": answer, "calls": calls, "tokens_in": tokens, "seconds": round(seconds, 1), "detail": detail}
