"""Rolling summary: what an agent with a small window really has.

The older history is walked in order in pieces. Every step is ONE call that sees only
the running summary plus the next piece, so no call exceeds the window. Compare with
`summary.make_summarizer`, which summarizes the whole older history in a single call.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from .tokens import token_estimate

# The chars/4 estimate ran 12% under the API count on the bundled history, but a first
# run with 1.15 sent steps of up to 69,000 real tokens (summaries tokenize worse than
# the estimate), so the rolling chain budgets with 1.35.
ESTIMATE_SAFETY = 1.35

ROLLING_SYSTEM = "You maintain a running summary of a long work session without losing critical data."
ROLLING_INSTRUCTIONS = (
    "Below is the RUNNING SUMMARY of a work-session history so far, then the NEXT SEGMENT "
    "of the history. Write the updated summary that covers everything so far, including "
    "the new segment. Keep EXACT: constraints, decisions, dropped approaches and numbers. "
    "Do not invent anything. If something is ambiguous, say so. Output only the updated "
    "summary.\n\n"
)
EMPTY_SUMMARY = "(nothing summarized yet)"


def _overhead() -> int:
    return token_estimate(ROLLING_SYSTEM + ROLLING_INSTRUCTIONS) + 60


def take_piece(text: str, start: int, cap_tokens: int) -> int:
    """End offset of the next piece: whole lines while they fit, else a character cut."""
    if cap_tokens < 1:
        raise ValueError("no room for a piece: the summary alone fills the window")
    end = start
    used = 0
    n = len(text)
    while end < n:
        nl = text.find("\n", end)
        line_end = n if nl == -1 else nl + 1
        size = token_estimate(text[end:line_end])
        if used + size > cap_tokens:
            if end == start:  # one line bigger than the whole piece: cut it
                return min(n, start + cap_tokens * 4)
            break
        used += size
        end = line_end
    return end


class RollingSummarizer:
    """`summarize(text) -> str` that walks `text` in window-sized steps.

    Drop-in for `arms.Summarizer`. `salt` separates repeats (each repeat gets its own
    chain); `cache_dir` makes a chain resumable; `steps` records every step.
    """

    def __init__(
        self,
        call: Callable[..., dict],
        model: str,
        window: int = 64_000,
        piece_tokens: int = 48_000,
        max_tokens: int = 16_000,
        salt: str = "",
        cache_dir: Path | None = None,
    ):
        self.call, self.model, self.window = call, model, window
        self.piece_tokens, self.max_tokens, self.salt = piece_tokens, max_tokens, salt
        self.cache_dir = cache_dir
        self.steps: list[dict] = []
        self._memo: dict[str, str] = {}

    def _step(self, summary: str, piece: str, index: int) -> tuple[str, dict]:
        key = hashlib.sha256(f"{self.salt}\0{summary}\0{piece}".encode()).hexdigest()[:20]
        path = self.cache_dir / f"step-{key}.json" if self.cache_dir else None
        if path and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            return saved["summary"], {**saved["record"], "from_cache": True}
        user = (
            ROLLING_INSTRUCTIONS
            + "RUNNING SUMMARY:\n"
            + summary
            + "\n\nNEXT SEGMENT OF THE HISTORY:\n"
            + piece
        )
        messages = [
            {"role": "system", "content": ROLLING_SYSTEM},
            {"role": "user", "content": user},
        ]
        estimate = token_estimate(ROLLING_SYSTEM + user)
        if estimate * ESTIMATE_SAFETY > self.window:
            raise RuntimeError(f"step {index} would exceed the window ({estimate} est. tokens)")
        response = self.call(self.model, messages, max_tokens=self.max_tokens)
        text = response["text"]
        if not text.strip():
            raise RuntimeError(
                f"step {index}: empty summary (finish_reason={response.get('finish_reason')})"
            )
        usage = response.get("usage", {})
        record = {
            "step": index,
            "piece_est_tokens": token_estimate(piece),
            "summary_in_est_tokens": token_estimate(summary),
            "prompt_est_tokens": estimate,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "summary_out_est_tokens": token_estimate(text),
            "finish_reason": response.get("finish_reason"),
            "seconds": response.get("seconds"),
        }
        if path:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"summary": text, "record": record}, ensure_ascii=False))
        return text, record

    def __call__(self, text: str) -> str:
        if text in self._memo:
            return self._memo[text]
        summary = EMPTY_SUMMARY
        start, index = 0, 0
        while start < len(text):
            room = int(self.window / ESTIMATE_SAFETY) - _overhead() - token_estimate(summary)
            cap = min(self.piece_tokens, room)
            end = take_piece(text, start, cap)
            index += 1
            summary, record = self._step(summary, text[start:end], index)
            self.steps.append(record)
            start = end
        self._memo[text] = summary
        return summary
