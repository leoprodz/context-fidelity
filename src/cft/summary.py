"""The compaction summarizer: one prompt, shared by the experiment runner and `diagnose`."""

from collections.abc import Callable

SUMMARY_SYSTEM = "You compress histories without losing critical data."
SUMMARY_INSTRUCTIONS = (
    "Summarize the following work-session history. Keep EXACT: constraints, "
    "decisions, dropped approaches and numbers. Do not invent anything. If "
    "something is ambiguous, say so.\n\n"
)


def make_summarizer(
    call: Callable[..., dict], model: str, max_tokens: int
) -> Callable[[str], str]:
    """Summarizer that caches by input text. `call` is `cft.api.chat` or a stand-in.

    `max_tokens` is the output budget, reasoning included. An empty summary would
    silently turn compaction into "no history", so it raises instead.
    """
    cache: dict[str, str] = {}

    def summarize(text: str) -> str:
        if text not in cache:
            messages = [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_INSTRUCTIONS + text},
            ]
            summary = call(model, messages, max_tokens=max_tokens)["text"]
            if not summary.strip():
                raise RuntimeError("summarizer returned an empty summary (output budget)")
            cache[text] = summary
        return cache[text]

    return summarize
