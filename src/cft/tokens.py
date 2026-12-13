"""Conservative token accounting.

SubQ's tokenizer is not public, so we never claim exact token counts.
`token_floor` is a lower bound any BPE-style tokenizer must exceed: each
whitespace-separated unit costs at least one token. `token_estimate` is the
usual chars/4 heuristic, used only for display.
"""

import re

_UNIT = re.compile(r"\S+")


def token_floor(text: str) -> int:
    """Lower bound on the number of tokens in `text`."""
    return len(_UNIT.findall(text))


def token_estimate(text: str) -> int:
    """Display estimate: max(words, chars/4)."""
    return max(token_floor(text), (len(text) + 3) // 4)
