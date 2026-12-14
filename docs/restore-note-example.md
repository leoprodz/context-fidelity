# Facts the compaction lost, restored

Produced by `cft audit`, by replay against the whole history: each fact below was answered correctly from the whole history and wrongly from the compaction summary plus the later turns. It lists only what the audit confirmed; other things may also be missing.

## Lost, fix verified (pinning the turn made the answer right on every replay)

- What version string is declared in fastapi/__init__.py? Answer: 0.168.0. Exact quote from turn t0012: "__version__ = "0.168.0""

## Lost, fix not verified (pinning the turn did not make every replay right, or was not run)

- What did the Read of fastapi/dependencies/__init__.py return? Answer: empty. Exact quote from turn t0046: "Warning: the file exists but the contents are empty."
- What did the Read of fastapi/openapi/__init__.py return? Answer: empty. Exact quote from turn t0081: "Warning: the file exists but the contents are empty."
