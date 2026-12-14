## Locate: which turns does the answer depend on?

`diagnose` tells you whether a short memory policy loses context. `locate` tells you
**where**: it finds the turns of your agent history that the answer depends on, hands
back a pin list, and proves that a short policy plus those pins passes.

This only works with a model that can hold the whole history in one request. "Replay
everything except this piece" is a controlled experiment only if the rest really is
still in view. Savant's 4M-token window makes that possible; a 200K window cannot do it
for a long session.

```bash
python -m cft locate --history my-session.jsonl \
  --question "What is the maximum number of parameters a public function may take?" \
  --expect-regex '\b11\b' --window 64000 --policy both --out results/locate-mine
```

Options: `--policy retrieval|compaction|both` (default both), `--repeats` (default 2),
`--max-calls` (search budget, default 60), `--segments` (default 8), `--concurrency`
(default 3), `--require-free` (stop before every batch unless the public pricing page lists
Savant as Free). Re-running with the same `--out` resumes from `calls.jsonl` and re-uses
every finished call.

### What it does

1. **Gate.** The full history must answer correctly on every repeat. If not, it prints
   NOT A MEMORY PROBLEM and stops: there is nothing to locate.
2. **Ablation search.** The history is cut into `--segments` contiguous segments of about
   equal size. For each one, the full history minus that segment goes to the model in one
   request. If the answer breaks, the failure is confirmed with a second run; a failure
   that does not reproduce is recorded as "unstable" and never trusted. Load-bearing
   segments are split in two and tested again, breadth first, down to single turns, until
   the call budget is spent. This is delta debugging (Zeller and Hildebrandt, 2002) where
   the test is "does the answer survive".
3. **Classification, by a fixed rule.** More than half of the segments load-bearing means
   SPREAD (a sum over notes scattered across the session, for example). At least one but
   not more than half means PINPOINT. None means NO SINGLE PIECE (the evidence is repeated,
   or the answer does not come from the history).
4. **Cross-check against your short policy, with no model involved.** For retrieval it
   lists which load-bearing turns the retriever selected at your window and which it
   missed, using the same selection code as the retrieval arm. For compaction it lists
   which are still verbatim in the recent window and which survive only as a summary.
5. **Repair and proof (PINPOINT only).** The pinned policy is the short policy's context
   plus the load-bearing turns verbatim at the top, inside the same window. It is replayed
   `--repeats` times and printed as FIX VERIFIED n/n or FIX NOT VERIFIED with the answers.
   The same policy is also replayed without the pins ("before"), so a pass you did not
   need to fix is reported as such. One more call sends the pins plus the question and
   nothing else (sufficiency).

### How to read the output

- `PIN THESE TURNS: 3, 41` is the block to paste into your agent setup: keep those turns
  verbatim at the top of the context, whatever else is dropped.
- `SPREAD` means removing most single segments broke the answer, so this search found no
  short list of turns to pin. It does not prove that no short list exists.
- `unstable` turns failed once and passed on the second run. They are not evidence.
- "budget ran out" means some segments were not tested or a load-bearing range was only
  narrowed, not reduced to single turns. Raise `--max-calls`.
- Every call is in `calls.jsonl` (kind, removed turn range, answer, pass or fail, input
  tokens); `result.json` has the full result.

### Limits

- **n is small.** One request per segment, one confirmation, 2 repeats for the proof. A
  pass of 2/2 is not a rate.
- **The model is stochastic.** Savant samples at temperature 1. A flaky full-history arm
  fails the gate; a flaky ablation can in principle fail twice by chance.
- **Ablation removes text and can change meaning.** Removing a turn can break the answer
  because the rest of the history no longer makes sense, not because the turn held the fact.
  The pin list is "turns whose removal breaks this answer", and the sufficiency check is
  there to catch a pin list that is necessary but not enough.
- **Cost is in calls, and they are large.** Every ablation call re-sends almost the whole
  history (hundreds of thousands of input tokens). A PINPOINT search with 8 segments costs
  roughly 8 + 8 per confirmed failure + 2 per level of splitting, plus the gate and the
  proof. On Savant's free tier that is time, not money; on a paid model it is not small.
- Answers are scored by the same matcher as `diagnose`. Prefer `--expect-regex` with word
  boundaries for small numbers: a bare number also matches a citation such as `[t0011]`.
