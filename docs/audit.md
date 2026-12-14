# cft audit: what did my agent's compaction lose?

`cft audit` needs no prepared question. It takes a session that the agent's own harness compacted (today: a Claude Code session file) and checks what the summary dropped.

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft audit --session ~/.claude/projects/<project>/<session>.jsonl \
  --require-free --propose-effort low --out audit-out
```

For an agent other than Claude Code, give a flattened history and the turn that holds the summary:

```bash
python3 -m cft audit --history flattened.jsonl --summary-turn 146 --out audit-out
```

## What it does

1. Splits the session at the compaction: BEFORE (the turns the summary replaced), SUMMARY (what the agent carried on with) and AFTER.
2. One request holds all of BEFORE plus SUMMARY and proposes up to 20 facts the summary dropped or blurred. Each has a turn id, an exact quote, a check question and a short answer.
3. Code, no model: drop items whose quote is not in the cited turn, and items whose answer already appears in SUMMARY.
4. Replay each survivor 2 times in two views: (a) SUMMARY plus the later turns that fit the window (default 200,000 tokens), (b) the whole history in one request. CONFIRMED LOST means (b) is right every time and (a) is wrong every time.
5. For confirmed items, pin the cited turn into view (a) and replay.

## Limits

- The proposer is a model, so its list is incomplete. A short list of confirmed items means the audit found few, not that nothing was lost.
- The model that proposes the items also answers them.
- The answer matcher is lenient and English only. On the real run it gave one false pass and one false fail (see `docs/audit-example.txt` and the README).
- With the default reasoning effort the single proposal request timed out on a 373,091-token session. `--propose-effort low` completed.

## Real output

`docs/audit-example.txt` is the verbatim output on a real 1,448-turn Claude Code session.
