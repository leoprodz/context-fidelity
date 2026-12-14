# cft audit: what did my agent's compaction lose?

`cft audit` needs no prepared question. It takes a session that the agent's own harness compacted (today: a Claude Code session file) and checks what the summary dropped.

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft audit --session ~/.claude/projects/<project>/<session>.jsonl \
  --require-free --propose-effort low --out audit-out
```

To audit your most recent Claude Code session without looking for the file, use `--latest` instead of `--session`: it takes the newest `~/.claude/projects/*/*.jsonl` by modification time, prints the path, and needs no scrub or conversion step. It stops with a clear message if that session holds no compaction.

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
6. With `--restore-note FILE`, write a short markdown note: one line per confirmed-lost item (question, expected value, exact quote and turn id), under "Lost, fix verified" or "Lost, fix not verified". Paste it into your session after the compaction. It works with `--rescore` too. Example: `docs/restore-note-example.md`.

## Limits

- The proposer is a model, so its list is incomplete. A short list of confirmed items means the audit found few, not that nothing was lost.
- The model that proposes the items also answers them.
- The answer matcher is a simple string check. An abstention ("cannot determine", "no puedo decir") fails even if it contains the expected value; matching ignores case and accents. The first real run used an older, lenient matcher that gave one false pass and one false fail; `python3 -m cft audit --rescore <folder>` re-grades a saved run offline with the current one.
- With the default reasoning effort the single proposal request timed out on a 373,091-token session. `--propose-effort low` completed.

## Real output

`docs/audit-example.txt` is the output of `--rescore` on the saved real run (1,448-turn Claude Code session). The first run's raw replies were re-graded offline by the strict matcher, and the one pinned replay it lacked (t0046) was then run for real, 2 more calls.
