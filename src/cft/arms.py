"""The three context arms: full history, compaction and retrieval."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import log

from .probe import Probe
from .scenario import Scenario, Turn, render_turn
from .tokens import token_estimate

WINDOW = 65_536

SYSTEM = (
    "You are a software agent with a work history. Answer only from the "
    "history. If a fact is missing, say so. Cite the turns you use as evidence "
    "by their id ([t0001])."
)


def history_text(turns: list[Turn]) -> str:
    return "".join(render_turn(t) for t in turns)


def question_block(probe: Probe) -> str:
    return f"\nFINAL USER QUESTION:\n{probe.question}\n"


def full_arm(scenario: Scenario, probe: Probe) -> list[dict]:
    content = (
        "FULL SESSION HISTORY:\n\n"
        + history_text(scenario.turns)
        + question_block(probe)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def pack_recent(turns: list[Turn], budget: int = WINDOW) -> list[Turn]:
    """Most recent turns that fit in the budget."""
    picked: list[Turn] = []
    used = 0
    for turn in reversed(turns):
        size = token_estimate(render_turn(turn))
        if used + size > budget:
            break
        picked.append(turn)
        used += size
    return list(reversed(picked))


Summarizer = Callable[[str], str]


def compact_arm(
    scenario: Scenario, probe: Probe, summarize: Summarizer, budget: int = WINDOW
) -> list[dict]:
    recent = pack_recent(scenario.turns, budget)
    cut = len(scenario.turns) - len(recent)
    older = scenario.turns[:cut]
    summary = summarize(history_text(older)) if older else "(no earlier history)"
    content = (
        "SUMMARY OF THE EARLIER HISTORY (compacted):\n"
        + summary
        + "\n\nRECENT HISTORY (verbatim):\n\n"
        + history_text(recent)
        + question_block(probe)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


@dataclass
class Chunk:
    id: str
    turn_id: str
    position: int
    text: str


def chunk_turns(turns: list[Turn], max_tokens: int = 4000) -> list[Chunk]:
    """Split turns into pieces of at most ~max_tokens, by lines."""
    chunks: list[Chunk] = []
    for position, turn in enumerate(turns):
        lines = render_turn(turn).splitlines(keepends=True)
        current: list[str] = []
        size = 0
        index = 0
        for line in lines:
            line_size = token_estimate(line)
            if current and size + line_size > max_tokens:
                chunks.append(Chunk(f"{turn.id}#{index}", turn.id, position, "".join(current)))
                index += 1
                current, size = [], 0
            current.append(line)
            size += line_size
        if current:
            chunks.append(Chunk(f"{turn.id}#{index}", turn.id, position, "".join(current)))
    return chunks


def _terms(text: str) -> list[str]:
    out: list[str] = []
    word: list[str] = []
    for char in text.lower():
        if char.isalnum():
            word.append(char)
        elif word:
            out.append("".join(word))
            word = []
    if word:
        out.append("".join(word))
    return out


def bm25_rank(chunks: list[Chunk], query: str, k1: float = 1.5, b: float = 0.75) -> list[Chunk]:
    docs = [_terms(c.text) for c in chunks]
    lengths = [len(d) for d in docs]
    avg = sum(lengths) / len(lengths) if lengths else 0.0
    freqs = [Counter(d) for d in docs]
    df: Counter = Counter()
    for freq in freqs:
        df.update(freq.keys())
    n = len(docs)
    q = _terms(query)
    scored = []
    for i, chunk in enumerate(chunks):
        score = 0.0
        for term in q:
            if term not in freqs[i]:
                continue
            idf = log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            tf = freqs[i][term]
            denom = tf + k1 * (1 - b + b * lengths[i] / avg) if avg else tf + k1
            score += idf * tf * (k1 + 1) / denom
        scored.append((score, i, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for score, _, chunk in scored if score > 0]


def rag_pick(turns: list[Turn], question: str, budget: int = WINDOW) -> list[Chunk]:
    """The chunks the retrieval arm keeps, in history order."""
    chunks = chunk_turns(turns)
    ranked = bm25_rank(chunks, question)
    picked: list[Chunk] = []
    used = 0
    for chunk in ranked:
        size = token_estimate(chunk.text)
        if used + size > budget:
            continue
        picked.append(chunk)
        used += size
        if used >= budget:
            break
    picked.sort(key=lambda c: (c.position, c.id))
    return picked


def rag_arm(scenario: Scenario, probe: Probe, budget: int = WINDOW) -> list[dict]:
    picked = rag_pick(scenario.turns, probe.question, budget)
    content = (
        "RETRIEVED FRAGMENTS OF THE HISTORY (not all of it):\n\n"
        + "\n".join(c.text for c in picked)
        + question_block(probe)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


# ---------- hybrid retrieval: BM25 + embeddings, reciprocal rank fusion ----------


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal rank fusion of ranked id lists. Ties keep the first list's order."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(item, len(first_seen))
    return sorted(scores, key=lambda item: (-scores[item], first_seen[item]))


def hybrid_pick(
    turns: list[Turn], question: str, embedding_ranked_ids: list[str], budget: int = WINDOW
) -> list[Chunk]:
    """Chunks kept by BM25 + embedding similarity fused with RRF, in history order.

    `embedding_ranked_ids` are chunk ids (same `chunk_turns` chunks) best first, made
    outside the core by scripts/embed_rank.py (the core stays stdlib-only).
    """
    chunks = chunk_turns(turns)
    by_id = {c.id: c for c in chunks}
    bm25_ids = [c.id for c in bm25_rank(chunks, question)]
    fused = rrf_fuse([bm25_ids, [i for i in embedding_ranked_ids if i in by_id]])
    picked: list[Chunk] = []
    used = 0
    for chunk_id in fused:
        chunk = by_id[chunk_id]
        size = token_estimate(chunk.text)
        if used + size > budget:
            continue
        picked.append(chunk)
        used += size
        if used >= budget:
            break
    picked.sort(key=lambda c: (c.position, c.id))
    return picked


def hybrid_arm(
    scenario: Scenario, probe: Probe, embedding_ranked_ids: list[str], budget: int = WINDOW
) -> list[dict]:
    picked = hybrid_pick(scenario.turns, probe.question, embedding_ranked_ids, budget)
    content = (
        "RETRIEVED FRAGMENTS OF THE HISTORY (not all of it):\n\n"
        + "\n".join(c.text for c in picked)
        + question_block(probe)
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
