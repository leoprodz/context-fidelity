# Context Fidelity Test

**Long-horizon agents compact their context and forget. recall reads the whole original session in one request: there is no index, no embeddings and no summary to build, any turn can answer, and every answer comes back with exact quotes that code checks.**

Compaction makes every long agent session forget. The original session files are the memory, and a 4M-token window can simply read them whole.

**Why read everything in one request instead of searching first:** a summary or a search index keeps only what someone guessed would matter, and the detail you need later can sit in any of the session's 1,448 turns. Reading the original whole throws nothing away before you ask.

![Three-stage diagram: a conveyor of cards, a robot arm lifting one yellow card from a tower, a clipboard with the card clipped to a note](docs/cft-how.jpg)

**On a public FastAPI coding session, 10 exact-detail questions, 3 runs each:** the agent after compaction answered 0 of 30; `cft recall`, reading the whole original session in one request, answered 21 of 30, each answer with a quote that code checks against the cited turn.

## Who it is for

Anyone running long Claude Code or other agent-harness sessions. After hours of work the harness compacts the context into a summary, and the agent carries on without exact details it had an hour ago: a version string, a tool result, a rule's exact wording. `cft recall` lets the agent, or you, ask the original session instead.

Paste the transcript into a chat and you get an answer from one reading of it. recall sends the original session once, returns exact quotes with turn ids, and code checks every quote against the cited turn before you see the answer.

## Use it

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft recall "What version string does fastapi/__init__.py declare?" --latest
# or several files, oldest first:   --session a.jsonl b.jsonl      or a whole project:   --project ~/.claude/projects/<project>
```

It prints the token estimate and the answer with exact quotes and turn ids. Code checks that every quote is an exact span of the cited turn, and "the record does not contain it" is printed as an abstention.

**Privacy: recall sends the full contents of the session files you point it at to the Savant API.** Use it on sessions you are comfortable sending.

### As an MCP tool

`cft mcp` is a stdio server (stdlib only) with one tool, `recall(question)`, so the agent can ask its whole history after its context was compacted. One line for Claude Code:

```bash
claude mcp add cft-recall --env SUBQ_API_KEY=your-key --env PYTHONPATH=/path/to/context-fidelity/src -- python3 -m cft mcp --latest
```

## The result

The FastAPI audit session (1,448 turns, compacted once). Ten questions fixed before any run ([behavior/recall-manifest.json](behavior/recall-manifest.json)): the three facts our audit found lost, plus the first seven exact details from before the compaction whose answer is not in the summary. Three runs per arm, scored by code, same model.

| | recall (whole history, one request) | agent's own view after compaction |
|---|---|---|
| Runs passed | 21 of 30 | 0 of 30 |
| Requests | 30 | 30 |

No index, no embeddings, no summaries to build. Full results and run logs: [results/](results/).

## How it uses Savant

- **The whole session in one request.** Savant takes the original session files whole (a 4M-token window), so every turn is in view and any of them can answer.
- **Quotes checked by code.** The answer cites turns; code checks each quote against the cited turn before you see it.
- **Same model in every view.** The test bench below replays the whole history, and the whole history minus one piece, with the same model, so only the context changes.

## The test bench

Context Fidelity Test is also a test bench for agent memory.

**`cft audit`: what did my agent's compaction lose?** For a Claude Code session that Claude Code itself compacted. No question to prepare.

```bash
export SUBQ_API_KEY=...        # your SubQ API key
export PYTHONPATH=src
python3 -m cft audit --latest --require-free --propose-effort low --out audit-out
```

`--latest` picks the most recently modified session file under `~/.claude/projects/` (it only reads it and prints which file it chose). One request reads everything the compaction replaced and proposes facts the summary dropped. Code removes proposals whose quote is not in the cited turn and those whose answer the summary already holds. Each survivor is replayed two ways, with what the agent really had (summary plus later turns) and with the whole history in one request. Add `--restore-note restore.md` and the tool writes a short note to paste into your session ([example](docs/restore-note-example.md)). Details in [docs/audit.md](docs/audit.md).

On the real 1,448-turn session (compacted by Claude Code from 373,091 to 14,167 tokens): 7 facts proposed, 4 dropped by code because the summary already held the answer, 3 confirmed lost and replayed: a version string (`0.168.0`) and two "empty file" warnings from file reads. Output: [docs/audit-example.txt](docs/audit-example.txt).

**`cft locate`: which turn does this answer depend on?** For any agent history and a question with one right answer.

```bash
python3 -m cft locate --history session.jsonl \
  --question "<a question with one right answer>" --expect "<the answer>" --window 64000
```

`locate` removes one piece of the history at a time, replays the rest, and reports the turns the answer depends on. It compares them with what your retriever selected and what your summary kept, then re-runs the short view with those turns pinned. More in [docs/locate.md](docs/locate.md).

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

PIN THESE TURNS: 3
34 model calls, 10,796,852 input tokens, 252 s.
```

The history is the bundled test history (generated from the public FastAPI repository), plus one synthetic rule turn that we planted at turn 3. Full output: [docs/locate-example.txt](docs/locate-example.txt).

**`cft diagnose`: same model, three views of the history** (everything, a summary at your window, search results at your window), with a verdict for one question:

| What happened | Verdict | Repair |
|---|---|---|
| The memory setup dropped what the answer needed | `LOST CONTEXT` | Fix memory. |
| The model fails even with everything in view | `NOT A MEMORY PROBLEM` | Change the model or the task. |
| Every setup answers correctly | `NOT CONTEXT-SENSITIVE` | Look elsewhere. |

The eight frozen behavior tasks from the same real session live in [behavior/](behavior/) with their checkers.

[Landing page](https://context-fidelity-test-production.up.railway.app/) · [Demo video](docs/demo/demo.mp4) · Built with SubQ Savant for the Contextmaxxing competition.

## Run it

Python 3.12 or newer and `git` (a few tests build a small throwaway repository). The tool itself uses only the standard library; `pytest` and `ruff` are for the checks.

```bash
git clone https://github.com/leoprodz/context-fidelity && cd context-fidelity
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
make check                         # offline: lint and tests, no API key needed
export SUBQ_API_KEY=...            # your SubQ API key
make diagnose-example              # one diagnose run on the bundled history
make locate-example                # the pinpoint and spread runs
```

Reproduce the recall result (needs the key; the scripts stop unless Savant is listed Free): `python3 behavior/recall_run.py --arms R,V`, then `python3 behavior/recall_report.py`. The frozen question manifest is hash-checked before any run. The numbers in `results/` are regenerated by `make results` (see [RESULTS.md](RESULTS.md)).

On your own agent (run from the repository root with `PYTHONPATH=src`):

```bash
export PYTHONPATH=src
python3 -m cft recall "<an exact detail from earlier in the session>" --session ~/.claude/projects/<project>/<session>.jsonl
python3 -m cft audit --session ~/.claude/projects/<project>/<session>.jsonl --propose-effort low --out audit-out
python3 -m cft diagnose --claude-session ~/.claude/projects/<project>/<session>.jsonl \
  --question "<a question with one right answer>" --expect "<the answer>" --window 64000
```

## Credits and license

MIT license (see [LICENSE](LICENSE)). The bundled scenarios are generated from [FastAPI](https://github.com/fastapi/fastapi) (MIT) at commit `db70c3c1a3369c2a0ae26ceb92239abaf305e17b`; the real session audited FastAPI at commit `a11076c7e22a1d756f3641e7e4a8d8b4b886b229`. The search method follows A. Zeller and R. Hildebrandt, "Simplifying and Isolating Failure-Inducing Input" (2002). Details in [NOTICE](NOTICE).
