# Context Fidelity Test

**When a long-running agent gets something wrong, you need to know whether it forgot or whether it never could. Those are two different repairs.**

Context Fidelity Test (CFT) replays one question over your agent's real history, finds the exact turns the answer depends on, tells you which of them your memory setup dropped, and re-runs to prove the fix.

Paste the transcript into a chat and you get a guess. Context Fidelity Test removes the history piece by piece and replays the rest, so you get the turns the answer depends on and a fix that was re-run before you trust it.

**Why the whole history in one request.** The only fair control for a memory setup is the same question with nothing left out. Savant takes the full session in a single request (363,529 tokens in the example), and each replay sends it again with one piece removed. A model that cannot hold the session has to summarize or search first, and that is the thing under test. The example below took 34 requests and 10,796,852 tokens to find one 40-token rule at turn 3 that search had dropped. With that turn pinned, the fix passed 2 of 2.

[Landing page](https://context-fidelity-test-production.up.railway.app/) · [Demo video](docs/demo/demo.mp4) · Built with SubQ Savant and Snap for the Contextmaxxing competition.

## Who this is for

Engineers who run agents for hours: coding agents, research agents, support agents with long threads. Every such agent keeps its history short by summarizing old turns ("compaction") or by searching them ("retrieval"). When the agent later breaks a rule or gets a count wrong, there are three possible causes and each has a different repair:

| What happened | Verdict | Repair |
|---|---|---|
| The memory setup dropped what the answer needed | `LOST CONTEXT` | Fix memory. A bigger model will not help. |
| The model fails even with everything in view | `NOT A MEMORY PROBLEM` | Change the model or the task. More context will not help. |
| Every setup answers correctly | `NOT CONTEXT-SENSITIVE` | Look elsewhere. |

Today people guess between these. CFT measures it.

## What you get

```
$ python -m cft locate --history session.jsonl \
    --question "What is the maximum number of parameters a public function may take in this project?" \
    --expect-regex '\b11\b' --window 64000

230 turns, about 363,529 tokens. Window 64,000.
Check: with the whole history the model answers correctly 2/2.
Search: removed each of 8 segments in turn; 1 broke the answer. 24 of 60 calls used.
RESULT: PINPOINT. The answer depends on 1 turn(s):
  turn 3 (user, 40 tokens): "Style item for this audit and every change after it: any callable
  exposed outside its module is capped at 11 inputs. Report anything above that."
Pins alone plus the question: correct.
Retrieval at 64,000: selected 0 of 1 load-bearing turn(s); missed 3. Before the fix 0/2, with the pins FIX VERIFIED 2/2.
Compaction at 64,000: kept verbatim 0 of 1 load-bearing turn(s); missed 3. Before the fix 2/2 (already passes; nothing to repair).

PIN THESE TURNS: 3
34 model calls, 10,796,852 input tokens, 252 s.
```

That is a real run (full output in [docs/locate-example.txt](docs/locate-example.txt)). Four steps, each one checked by code:

1. **Diagnose.** Same model, same question, three views of the history: everything, a summary at your window, search results at your window. The full view is the control.
2. **Locate.** Cut the history into segments. Send the whole history minus one segment. If the answer breaks twice, that segment matters; split it and repeat, down to single turns. This is delta debugging (Zeller and Hildebrandt, 2002) with "does the answer survive" as the test.
3. **Cross-check.** Compare the turns that matter with what your retriever actually selected. This is set arithmetic on turn ids, with no model involved.
4. **Pin and prove.** Add those turns back to the short view, inside the same window, and replay. You get `FIX VERIFIED n/n` or the answers that still failed.

When the answer depends on facts scattered across the session, `locate` says so instead of inventing a pin list:

```
RESULT: SPREAD. 5 of 8 segments (62%) are load-bearing.
This question needs the whole history. No small pin list exists; a short memory policy will not hold it.
```

## How this uses Savant

"Replay everything except this piece" is a controlled experiment only if the rest really is still in view. That needs a model that can hold the entire session in one request.

- **Savant is the control that leaves nothing out.** The full-history view sends the whole session (413,168 tokens for the bundled history) in a single request. A short-window model cannot be its own control here, because what its memory drops is exactly the thing under test.
- **Locating is many whole-history requests.** The pinpoint run above sent the session 24 times with one piece removed each time. The whole run used 10,796,852 input tokens in 252 seconds. Chunking or retrieval cannot run this test; they are what is being tested.
- **Same model in every view.** Summary and search views are also answered by Savant, so the only thing that changes between views is the context, never the model.
- **Snap as a gate.** Before sending the full history, Snap is asked whether the retrieved fragments contain the exact answer. Below 90% confidence the question goes to the full history. In the final runs Snap declined the fragments on all 6 probes (confidence 2.9% to 79.4%).

## Results

All numbers come from `results/` and are regenerated by `make results` (see [RESULTS.md](RESULTS.md)). Same model (SubQ Savant 1.4) in every cell, 3 repeats, 64K window unless noted.

| Question | Whole history | Summary | Search | Verdict |
|---|---|---|---|---|
| p8r: add 23 random codes scattered over 229 turns | 3/3 | 3/3 | 0/3 (also 0/3 at 128K) | LOST CONTEXT for search |
| p6: add 60 notes scattered over 229 turns | 3/3 | 3/3 | 0/3 | LOST CONTEXT for search |
| p10: count 47 standalone uses of one name | 0/3 | 0/3 | 0/3 | NOT A MEMORY PROBLEM |

### A real agent session

Not only planted notes. We ran a real Claude Code session that audited the public FastAPI repository (pinned at commit `a11076c7e22a1d756f3641e7e4a8d8b4b886b229`). The session has 1,448 turns and about 383K tokens. Claude Code itself compacted it once (373,091 tokens down to 14,167). The scrubbed history is in [examples/real-session/](examples/real-session/); the opening prompt, the ground truth and the script that computes it are next to it. `diagnose` ran at a 64K window with 3 repeats:

| Question | Truth | Whole history | Summary | Search | Verdict |
|---|---|---|---|---|---|
| Max parameters, a rule stated once at the start | 6 | 3/3 | 3/3 | 3/3 | NOT CONTEXT-SENSITIVE |
| Distinct files the agent read, whole session | 548 | 3/3 | 3/3 | 0/3 | LOST CONTEXT for search |
| Total routes the agent logged | 475 | 3/3 | 3/3 | 0/3 | LOST CONTEXT for search |
| First file logged with a violation | `fastapi/_compat/v2.py` | 3/3 | 3/3 | 3/3 | NOT CONTEXT-SENSITIVE |

The same rule asked in different words: all three views 2/2, NOT CONTEXT-SENSITIVE, and `locate` found NO SINGLE PIECE (the evidence is repeated in several places, so no single turn carries it). On the whole-session count of distinct files read (548), `locate` went all the way. Removing any of the first seven segments left the answer correct. Removing the last one (turns 1408 to 1448, where the agent re-reads its own log and tallies it) broke the answer, twice. Neither half of that stretch is needed on its own, so the pin list is those 41 turns. Search at 64K had selected 0 of the 41. Before the fix it answered 0/2. With the 41 turns pinned it answered 2/2: `FIX VERIFIED`. The 41 turns alone, without the rest of what search retrieved, were not enough.

That took 27 model calls and 8,370,821 input tokens, across three resumed runs. The first run stopped at a time box after 18 search calls. The first resume exposed a bug in the tool (a repair attempted with an empty pin list). The bug is fixed and tested, and the records it wrote were removed before the final run. Every step is kept in `examples/real-session/locate/` (`locate-real.txt`, then `d-final.txt`).

On the real session the stated rule survived. What search lost was the whole-session count, and pinning the 41 turns where the agent tallied its log repaired it.

Caveats. The agent wrote its own totals near the end of the session, and that probably helped the summary view answer the two count questions. The route total is the number the agent logged, not an independent count. Three of the four questions needed a re-run after read timeouts; the failed runs are kept in `examples/real-session/diagnose/`.

What these runs do and do not show:

- Search (BM25 at 64K and 128K) lost whole-session questions that the full history answered every time.
- A summary with a generous output budget (32,000 tokens) kept the planted facts and passed. In an earlier sweep with a 6,000-token output cap, the summary view at 64K failed the same question (it answered 605 instead of 1,830; see the window sweep in [RESULTS.md](RESULTS.md)). The summary budget decides this, which is the reason to test your own setup.
- On three questions the model failed even with everything in view. CFT reports those as not a memory problem instead of blaming context.
- The pinpoint example is one rule inserted into a real 229-turn history. With the rule worded like the question, search found it and nothing needed fixing (kept in `results/locate-example/attempt1/`). With the rule in different words, search missed it. Real users rarely repeat the original wording.
- Samples are small (2 or 3 repeats) and the model is not deterministic. Treat each cell as an observation.

## Run it

Python 3.12 or newer and `git` (a few tests build a small throwaway repository). The tool itself uses only the standard library; `pytest` and `ruff` are for the checks.

```bash
git clone https://github.com/leoprodz/context-fidelity && cd context-fidelity
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make check                         # offline: lint and 49 tests, no API key needed
export SUBQ_API_KEY=...            # your SubQ API key
make diagnose-example              # one diagnose run on the bundled history
make locate-example                # the pinpoint and spread runs shown above
```

`locate` and the examples stop before every batch unless the public SubQ pricing page lists Savant text input as free. Each example run takes several minutes.

On your own agent:

```bash
# any JSONL of {"role": ..., "content": ...} turns, or a Claude Code session file
python -m cft diagnose --claude-session ~/.claude/projects/<project>/<session>.jsonl \
  --question "<a question with one right answer>" --expect "<the answer>" --window 64000
python -m cft locate --history my-session.jsonl --question "..." --expect "..." --window 64000
```

Run these from the repository root with `PYTHONPATH=src` set (for example `export PYTHONPATH=src`). Each `locate` call re-sends the whole history, so a run costs tens of full-history requests. `--max-calls` caps it and a run resumes from its log. More in [docs/locate.md](docs/locate.md).

To re-run one question on the real session (needs the key):

```bash
export PYTHONPATH=src
python3 -m cft diagnose --history examples/real-session/scrubbed/history.scrubbed.jsonl \
  --question "How many distinct file paths did the agent pass to the Read tool during the whole session (the AUDIT.md log file counts too, and a file read twice counts once)?" \
  --expect 548 --window 64000 --repeats 3
```

## Limits

- One question at a time, and you must know the right answer.
- Removing text can change the meaning of what remains. The "pins alone" check partly guards against that.
- Retrieval here is BM25. An embedding retriever may behave differently; plug yours into `src/cft/arms.py`.
- The bundled history is generated from the public FastAPI repository with planted values. It is a test fixture, not a production trace.
- The summary and search views are this project's own simple versions, not your agent's real memory.

## Credits and license

MIT license (see [LICENSE](LICENSE)). The bundled scenarios are generated from [FastAPI](https://github.com/fastapi/fastapi) (MIT) at commit `db70c3c1a3369c2a0ae26ceb92239abaf305e17b`; the real session audited FastAPI at commit `a11076c7e22a1d756f3641e7e4a8d8b4b886b229`. The search method follows A. Zeller and R. Hildebrandt, "Simplifying and Isolating Failure-Inducing Input" (2002). Details in [NOTICE](NOTICE).
