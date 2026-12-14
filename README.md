# Context Fidelity Test

**Long-horizon agents compact their context and forget. recall reads the whole original session in one request, so there is no index, no embeddings and no summary to build or keep fresh before you can ask, and the answer can come from any turn; in our test a 64K rival that builds notes and searches them scored the same (20 of 30 vs 21 of 30), so the gain is that nothing has to be set up, not higher accuracy.**

**Why read everything in one request instead of searching first:** searching needs an index, embeddings or summary built and kept fresh before you can ask, and it can only find what the search surfaces; reading the whole original session needs none of that and lets any turn answer. It is a design choice with a cost (the whole session is sent each time), and the rival tie above shows it is not more accurate.

![Three-stage diagram: a conveyor of cards, a robot arm lifting one yellow card from a tower, a clipboard with the card clipped to a note](docs/cft-how.jpg)

**Measured on one public session, 30 runs each:** after compaction the agent's own view answered 0 of 30; recall over the whole history 21 of 30; a 64K small-context rival 20 of 30, a tie with the rival. Details under "Measured on the public real session".

## The pain, and the answer

You run Claude Code or another agent harness for hours. The context fills up, the harness compacts it into a summary, and the agent carries on without exact details it had an hour ago: a version string, a tool result, a rule's exact wording. The usual fixes are memory layers you build, tune and then have to trust: indexes, embeddings, running summaries.

`cft recall` is the other way. No index, no embeddings, no summaries: the original session files are the memory, and each question is answered from all of them in one request (the model window is 4M tokens).

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft recall "What version string does fastapi/__init__.py declare?" --latest
# or several files, oldest first:   --session a.jsonl b.jsonl      or a whole project:   --project ~/.claude/projects/<project>
```

It prints the token estimate, refuses clearly above the window, and prints the answer with exact quotes and turn ids. Code checks that every quote is an exact span of the cited turn; an answer with no exact quote is marked unsupported, and "the record does not contain it" is printed as an abstention.

Paste the transcript into a chat and you get an answer from one reading of it. recall sends the original session once, returns exact quotes with turn ids, and code checks every quote against the cited turn before you see the answer.

**Privacy: recall sends the full contents of the session files you point it at to the Savant API.** Use it only on sessions you are comfortable sending.

**For an agent whose session compacted: an MCP server.** `cft mcp` is a stdio server (stdlib only) with one tool, `recall(question)`, so the agent can ask its whole history instead of trusting its summary. One line for Claude Code:

```bash
claude mcp add cft-recall --env SUBQ_API_KEY=your-key --env PYTHONPATH=/path/to/context-fidelity/src -- python3 -m cft mcp --latest
```

### Measured on the public real session

The FastAPI audit session (1,448 turns, compacted once). Ten questions fixed before any run ([behavior/recall-manifest.json](behavior/recall-manifest.json)): the three facts our audit found lost, plus the first seven exact details from before the compaction whose answer is not in the summary. Three runs per arm, scored by code, same model.

| | recall (whole history, one request) | agent's own view after compaction | small-context rival (64K per call) |
|---|---|---|---|
| Runs passed | 21 of 30 | 0 of 30 | 20 of 30 |
| Questions solved (2 of 3 runs) | 7 of 10 | 0 of 10 | 7 of 10 |
| Timeouts or errors | 0 | 0 | 0 |
| Requests | 30 | 30 | 90 (plus notes built once) |

Plain reading: the agent's own view after compaction answered none of them; it abstained on all 30, which is the honest behavior of a summary that lacks the detail. **recall and the strong small-context rival tied (7 of 10 each).** We do not claim retrieval cannot match; for these questions it did. The case for recall is that nothing has to be built, tuned or kept fresh before you ask (a design choice with a cost: the whole session is sent in one request), and every answer comes with quotes that code checks, not that it beats a well-built memory.

Two disclosures. First, quotes: recall's answer carried an exact, verified quote in 13 of 30 runs; in 14 the model's quote was not an exact span (whitespace and tab handling), so those answers are marked unsupported. Second, our seven exact-detail truths are the trailing empty numbered line that the Read tool prints, so many wrong answers say N-1, the last line with text. That was our question design flaw, frozen before the run and counted as misses. Read after the fact, accepting N or N-1 for those seven (a post-hoc reading, not the frozen rule): recall 29 of 30, rival 27 of 30, compaction 0 of 30. Details: [results/recall/summary.md](results/recall/summary.md).

One session, public data, our own rival and questions; this is exploratory.

## The test bench: did the compaction change what the agent does? Eight frozen tasks

One real Claude Code session (an audit of the public FastAPI repository, 1,448 turns, compacted once by Claude Code). Before any model ran, we froze eight tasks from it ([behavior/manifest.json](behavior/manifest.json), with hashes), each with a checker that is plain code. Every task continues the real audit at a point after the compaction. Each ran three times per setup, same model, same task text, 8K output limit.

| | Whole history | Real compaction summary + later turns | Small-context rival (64K per call) |
|---|---|---|---|
| Cases solved (checker passes in 2 of 3 runs) | 8 of 8 | 8 of 8 | 8 of 8 |
| Runs passed | 24 of 24 | 24 of 24 | 23 of 24 |
| Runs that did not complete (timeouts, errors, empty replies) | 0 | 0 | 0 |
| Model requests | 24 | 24 | 72 (plus 11 to build its notes) |

Plain reading: **we found no behavior regression in this session. The long-context advantage was not shown against a competent external memory.** The compaction summary kept every rule and convention the tasks needed, and the rival, which searches the whole history, tied. The one rival miss was a formatting slip ("RULE 1 (httpx)" instead of "rule1 httpx"), counted as a miss because the checker was frozen. Per-case numbers are in [results/behavior/summary.md](results/behavior/summary.md), every answer in `results/behavior/runs.jsonl`.

What this does and does not show:
- It does not show that compaction is harmless. It shows one session whose summary was good. The tasks are mechanical (apply the house rules to the next file) and all eight come from one session; seven need two separated fragments (the rules at turn 1 and a later convention), one needs only the rules.
- The rival is our best attempt, not the best possible one: it reads the history in 24K blocks into a short structured ledger, searches the original text with keyword search (BM25), reads neighbouring turns, can search literally and run Python over the whole history, and makes three calls of at most 64K tokens each. We skipped embeddings (this repo's core has none). Its last ledger block came back cut short; the case that used it still passed 3 of 3.
- We did not run the repair experiment (restore note against a same-length control note), because it needs a case where the whole history passes and the compaction fails, and there was none.

To re-run it (needs the key; stops unless Savant is listed Free): `python3 behavior/run_behavior.py`, then `python3 behavior/report.py`. The frozen manifest, the checker and the history are hash-checked before any run.

## The test bench commands

This is for anyone running long Claude Code or other agent sessions. `cft audit` reads a compacted session in one request, lists facts the summary dropped, replays each one and writes a note you can paste back. `cft diagnose` and `cft locate` do the same for one question you already know the answer to. The tool stores nothing; it is a check, not a memory layer.

On the one real session it found three small lost facts (a version string and two "empty file" warnings). Pinned back, one repair passed 2 of 2, one 1 of 2 and one 0 of 2. It detects some behavior differences and checks the repairs it proposes; it does not promise to return everything a compaction lost.

Paste the transcript into a chat and you get an answer from one reading of it. Context Fidelity Test runs the same task several times against each memory setup and scores every answer with code, so a difference is a count, not an opinion.

**How the replays are built.** Our controlled replays send the whole session to Savant in one request, so everything except the removed piece stays in view. That is how we implemented it. It is not a proof that a short-context system with external memory cannot do the same job; the rival test above is our attempt at that comparison, and it tied.

[Landing page](https://context-fidelity-test-production.up.railway.app/) · [Demo video](docs/demo/demo.mp4) · Built with SubQ Savant for the Contextmaxxing competition.

## Two things you can run today

**1. "What did my agent's compaction lose?"** For a Claude Code session that Claude Code itself compacted. No question to prepare.

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft audit --latest --require-free --propose-effort low --out audit-out
```

`--latest` picks the most recently modified session file under `~/.claude/projects/` (it only reads it, prints which file it chose and asks nothing). The audit then sends that whole session to the Savant API, as it always does, so check that you are comfortable with that. If that session was never compacted, the tool says so and stops; use `--session <file>` to pick another one.

Add `--restore-note restore.md` and the tool also writes a short note to paste into your session: one line per confirmed-lost item (question, answer, exact quote and turn id), with the items whose pinned fix did not verify under their own heading ([example](docs/restore-note-example.md)). It works with `--rescore FOLDER`, which re-grades a saved run offline.

One request reads everything the compaction replaced and proposes facts the summary dropped. Code removes proposals whose quote is not in the cited turn, and those whose answer the summary already holds. Each survivor is replayed two ways: with what the agent really had (summary plus later turns) and with the whole history in one request. Then the lost facts are pinned back and re-run. Details in [docs/audit.md](docs/audit.md).

Real result, on a real 1,448-turn Claude Code session that was compacted from 373,091 to 14,167 tokens (Claude Code's own counts of its context before and after; the 245,652 and 3,224 in [docs/audit-example.txt](docs/audit-example.txt) are our characters-divided-by-4 estimates of only the replaced turns and the summary text, so they are smaller on purpose):

- 7 facts proposed. 4 were dropped by code because the summary already held the answer. 3 were left to replay.
- 3 confirmed lost, 0 unstable, as graded by the strict matcher. (The first run printed 2 confirmed and 1 unstable, because the old matcher missed one correct answer written in Spanish.)
- All three confirmed items are small: a version string (`0.168.0`) and two "empty file" warnings from file reads. This compaction lost almost nothing the audit could confirm. Your own sessions may differ.
- Re-run with the lost turns pinned (`cft audit --rescore`, strict matcher): the version string is solid, 2/2. One empty-file warning is 1/2: its first answer said it could not tell whether the file was empty, and the strict matcher no longer counts that as right. The other empty-file warning is 0/2: both pinned answers said they could not tell. So only one of the three repairs is verified.
- 19 model calls (17 in the first run, 2 for the later pinned replay), 4,576,625 input tokens, 0 paid spend.

Read it as a method that works on one session, not as a verdict on compaction. The list of proposals is incomplete by construction, the model that proposes the facts is the model that answers them, and the matcher is strict about abstentions but still simple (case and accent insensitive, English and Spanish for a few words, no paraphrase checking). With the default reasoning effort the proposal request timed out twice, about 21 minutes, which is why the command uses `--propose-effort low`.

**2. "Which turn did my search or summary drop for this question, and does pinning it fix it?"** For any agent history and a question with one right answer.

```bash
python3 -m cft locate --history session.jsonl \
  --question "<a question with one right answer>" --expect "<the answer>" --window 64000
```

`locate` removes one piece of the history at a time, replays the rest, and reports the turns the answer depends on. It compares them with what your retriever selected and what your summary kept, then re-runs the short view with those turns pinned. More in [docs/locate.md](docs/locate.md).

## Who this is for

Engineers who run agents for hours: coding agents, research agents, support agents with long threads. Most such agents keep their history short by summarizing old turns ("compaction") or by searching them ("retrieval"). When the agent later breaks a rule or gets a count wrong, there are three possible causes, and each has a different repair:

| What happened | Verdict | Repair |
|---|---|---|
| The memory setup dropped what the answer needed | `LOST CONTEXT` | Fix memory. |
| The model fails even with everything in view | `NOT A MEMORY PROBLEM` | Change the model or the task. |
| Every setup answers correctly | `NOT CONTEXT-SENSITIVE` | Look elsewhere. |

`diagnose` gives the verdict for one question: same model, three views of the history (everything, a summary at your window, search results at your window).

## What `locate` prints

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

**This rule was planted by us.** The history is the bundled test history (generated from the public FastAPI repository, 229 turns), plus one rule turn that we added at turn 3. We first worded the rule like the question, and search found it, so nothing needed fixing (kept in `results/locate-example/attempt1/`). We then reworded it so search would miss it. The example shows what the output looks like and that the method finds a planted turn. It does not show how often real agents lose rules this way. Full output: [docs/locate-example.txt](docs/locate-example.txt).

Four steps, each checked by code:

1. **Diagnose.** Same model, same question, three views of the history.
2. **Locate.** Cut the history into segments. Send the whole history minus one segment. If the answer breaks twice, that segment matters; split it and repeat, down to single turns. This is delta debugging (Zeller and Hildebrandt, 2002) with "does the answer survive" as the test. Removing text can change what is left, and turns can matter in combination, so a result is the turns found in these runs, not a proof that no other set works.
3. **Cross-check.** Compare the turns that matter with what your retriever selected. This is set arithmetic on turn ids, with no model involved.
4. **Pin and re-run.** Add those turns back to the short view, inside the same window, and replay. The tool prints `FIX VERIFIED n/n` when all n re-runs pass, or the answers that still failed. With 2 re-runs, that is a check, not a guarantee.

When removing most segments breaks the answer, `locate` says so instead of inventing a pin list. In the example below, 5 of 8 segments were load-bearing:

```
RESULT: SPREAD. 5 of 8 segments are load-bearing.
Removing most single segments broke the answer, so this search found no short list of turns to pin.
```

## Earlier functional checks with planted values (not the main argument)

The tables below use histories where we planted values and then asked for sums, which a short pipeline that cannot run code gets wrong by design. They show the tool works; they are not evidence about real agents. The main result is at the top.

The contest question is whether a short-context model with retrieval could do what the whole-history request does. We built two fairer short arms and ran them on the same questions, at the same 64K window ([docs/arms2.md](docs/arms2.md), measured table in [docs/arms2-table.md](docs/arms2-table.md)):

- **Rolling summary 64K.** The agent writes its own summary step by step, each step seeing the running summary plus the next piece, never more than the window.
- **Hybrid search 64K.** Keyword search (BM25) and an open embedding model, fused by rank, same budget as the keyword arm.

| Question (right answer) | Whole history | One-call summary (see note) | Rolling summary 64K | Keyword search 64K | Hybrid search 64K |
|---|---|---|---|---|---|
| p6: add 60 notes (1830) | 3/3 | 3/3 | 2/3 (one run timed out; the other two chains were right) | 0/3 | 0/3 |
| p8r: add 23 codes (13539) | 3/3 | 3/3 | 1/3 | 0/3 | 0/3 |
| Real session: distinct files read (548) | 3/3 | 3/3 | 1/3 (two chains returned an empty summary; the third was right) | 0/3 | 3/3 |
| Real session: total routes (475) | 3/3 | 3/3 | 1/3 (two chains returned an empty summary; the third was right) | 0/3 | 3/3 |

Note on the "One-call summary" column: that arm reads the whole older history in one request and summarizes it, so it is itself a long-context call. It is not a short-context method. Its answer step is short, its summary step is not.

Plain reading:

- No short arm matched the whole history on every question. In this four-question table the whole history passed every question in every run. Elsewhere in this README the whole history failed three questions (the model failed even with everything in view), so this sentence covers only these four.
- Rolling summary was right on p6 in the two chains that finished (one run timed out) and missed p8r in two of three runs (13019 and 12994 instead of 13539). The table counts every run, so a timeout or an empty summary is not a pass: rolling is 2/3, 1/3, 1/3 and 1/3.
- Hybrid search kept more of the planted facts than keyword search (31 of 60 notes against 17 of 60 on p6) but still gave wrong totals on p6 and p8r.
- Hybrid search was right 3/3 on the two real-session questions. The reason is that the real session ends with the agent restating its own totals, and hybrid search kept the end of the history. That is reading a stated number, not adding up facts spread over the session. These two questions do not show a need for the whole history. The two planted questions, where the facts are spread out and never restated, are where the short arms failed most often.
- Failed chains: on the real session, 2 of 3 rolling chains returned an empty summary (the 16,000-token output cap was spent on reasoning). On p6, one chain timed out. Only one real-session rolling chain gave an answer, so there is no spread estimate for it.
- Not run: hybrid search at 128K, and the whole-history arm was not re-run (its numbers come from the earlier runs below).
- These are our simple versions of rolling summary and hybrid search, with settings fixed before the run and not tuned. A better-built short-context pipeline might do better. We did not test that.

## How this uses Savant

Our "replay everything except this piece" runs send the whole session in one request, so the rest of the history is in view. That is a property of how we built the tool, and it needs a model that can hold the whole session.

- **The whole-history view leaves nothing out.** It sends the whole session in a single request (413,168 tokens for the bundled history). A short-window model running the same search over chunks would be testing its own memory with its own memory. (We later built the strong small-context rival described at the top; it tied.) We did not build or measure that alternative.
- **Locating is many whole-history requests.** The pinpoint run above sent 24 requests, each the whole history minus one piece, and used 10,796,852 input tokens in 252 seconds.
- **Same model in every view.** Summary and search views are also answered by Savant, so only the context changes between views, never the model.

## Results

All numbers come from `results/` and are regenerated by `make results` (see [RESULTS.md](RESULTS.md)). Same model (SubQ Savant 1.4) in every cell, 3 repeats, 64K window unless noted.

| Question | Whole history | Summary (one call, see note above) | Search | Verdict |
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

The same rule asked in different words: all three views 2/2, NOT CONTEXT-SENSITIVE, and `locate` found NO SINGLE PIECE (the evidence is repeated in several places, so no single turn carries it). On the whole-session count of distinct files read (548), `locate` went all the way. Removing any of the first seven segments left the answer correct. Removing the last one (turns 1408 to 1448, where the agent re-reads its own log and tallies it) broke the answer, twice. Neither half of that stretch was needed on its own, so the pin list is those 41 turns. Search at 64K had selected 0 of the 41. Before the fix it answered 0/2. With the 41 turns pinned it answered 2/2. The 41 turns alone, without the rest of what search retrieved, were not enough.

That took 27 model calls and 8,370,821 input tokens, across three resumed runs. The first run stopped at a time box after 18 search calls. The first resume exposed a bug in the tool (a repair attempted with an empty pin list). The bug is fixed and tested, and the records it wrote were removed before the final run. Every step is kept in `examples/real-session/locate/` (`locate-real.txt`, then `d-final.txt`).

Caveats. The agent wrote its own totals near the end of the session, and that probably helped the summary view answer the two count questions (the hybrid-search result above has the same cause). The route total is the number the agent logged, not an independent count. Three of the four questions needed a re-run after read timeouts; the failed runs are kept in `examples/real-session/diagnose/`.

### Which token size is which

Several sizes appear in this README. They count different things.

- **363,529** tokens: the history in the pinpoint example (230 turns), estimated as characters divided by 4. **363,489** is the same kind of estimate for the 229-turn history in the spread example.
- **413,168** tokens: the input tokens the API counted for one whole-history request on the bundled p6 history. It is a different history and a different way of counting from 363,529, so the two are not meant to match.
- **About 383K** (382,707, characters divided by 4): the whole real session, 1,448 turns.
- **373,091** tokens: the size Claude Code reported for that session at the moment it compacted it, partway through. It is Claude Code's own count, not ours.
- Why `locate` uses 2 repeats and `diagnose` uses 3: `locate` sends the whole history dozens of times, so each extra repeat is expensive. `diagnose` sends it a few times. This is also why the real-session "before the fix" check reads 0/2 (from `locate`) while the diagnose table reads 0/3 for the same search view: they are separate runs with different repeat counts.

### What these runs do and do not show

- Search (BM25 at 64K and 128K) lost whole-session questions that the full history answered every time. Hybrid search lost the planted ones and not the real-session counts (section above).
- A summary with a generous output budget (32,000 tokens) kept the planted facts and passed. In an earlier sweep with a 6,000-token output cap, the summary view at 64K failed the same question (it answered 605 instead of 1,830; see the window sweep in [RESULTS.md](RESULTS.md)). The summary budget decides this, which is the reason to test your own setup.
- On three questions the model failed even with everything in view. CFT reports those as not a memory problem for those runs, instead of blaming context.
- Samples are small (2 or 3 repeats) and the model is not deterministic. Treat each cell as an observation.

## Run it

Python 3.12 or newer and `git` (a few tests build a small throwaway repository). The tool itself uses only the standard library; `pytest` and `ruff` are for the checks.

```bash
git clone https://github.com/leoprodz/context-fidelity && cd context-fidelity
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make check                         # offline: lint and 67 tests, no API key needed
export SUBQ_API_KEY=...            # your SubQ API key
make diagnose-example              # one diagnose run on the bundled history
make locate-example                # the pinpoint and spread runs shown above
```

`audit`, `locate` and the examples stop before every batch unless the public SubQ pricing page lists Savant text input as free. Each example run takes several minutes.

On your own agent (run from the repository root with `PYTHONPATH=src`):

```bash
export PYTHONPATH=src
# what did the compaction lose? (a Claude Code session that was compacted)
python3 -m cft audit --session ~/.claude/projects/<project>/<session>.jsonl --propose-effort low --out audit-out
# one question with one right answer: any JSONL of {"role": ..., "content": ...} turns, or a Claude Code session file
python3 -m cft diagnose --claude-session ~/.claude/projects/<project>/<session>.jsonl \
  --question "<a question with one right answer>" --expect "<the answer>" --window 64000
python3 -m cft locate --history my-session.jsonl --question "..." --expect "..." --window 64000
```

Each `locate` call re-sends the whole history, so a run costs tens of full-history requests. `--max-calls` caps it and a run resumes from its log.

To re-run one question on the real session (needs the key):

```bash
python3 -m cft diagnose --history examples/real-session/scrubbed/history.scrubbed.jsonl \
  --question "How many distinct file paths did the agent pass to the Read tool during the whole session (the AUDIT.md log file counts too, and a file read twice counts once)?" \
  --expect 548 --window 64000 --repeats 3
```

To re-run the fair short arms, see [docs/arms2.md](docs/arms2.md) and the commands at the top of `scripts/run_arms2.py`.

## Limits

- `audit` reads one compacted Claude Code session at a time (other agents need a flattened history and the summary turn). `diagnose` and `locate` take one question at a time, and you must know the right answer.
- Removing text can change the meaning of what remains. The "pins alone" check partly guards against that.
- Our summary, keyword search, rolling summary and hybrid search are simple versions, not your agent's real memory. Plug yours into `src/cft/arms.py`.
- The bundled history is generated from the public FastAPI repository with planted values. It is a test fixture, not a production trace. The pinpoint rule was added by us.
- Answers are checked by a simple string matcher. An abstention ("cannot determine", "no puedo decir") is a fail even if it mentions the expected value. It is case and accent insensitive, and it does not judge paraphrases.
- Results here are from one real session and a few planted questions. No claim is made about how often real agents lose facts.

## Credits and license

MIT license (see [LICENSE](LICENSE)). The bundled scenarios are generated from [FastAPI](https://github.com/fastapi/fastapi) (MIT) at commit `db70c3c1a3369c2a0ae26ceb92239abaf305e17b`; the real session audited FastAPI at commit `a11076c7e22a1d756f3641e7e4a8d8b4b886b229`. The search method follows A. Zeller and R. Hildebrandt, "Simplifying and Isolating Failure-Inducing Input" (2002). Details in [NOTICE](NOTICE).
