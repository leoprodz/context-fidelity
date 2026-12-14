#!/usr/bin/env python3
"""Rank the retrieval chunks of a history by embedding similarity to a question.

Optional step for the hybrid arm; CFT's core stays stdlib-only. Needs
sentence-transformers, for example:
  PYTHONPATH=src uv run --no-project --with sentence-transformers \
    python scripts/embed_rank.py --history H.jsonl --question "..." --out ranks.json

Model: BAAI/bge-small-en-v1.5 (open, 512-token input). A chunk can be about 4,000 tokens,
so each chunk is cut into ~1,500-character windows and scored by its best window.
Writes {"model", "chunks", "questions": {question: [chunk ids, best first]}, "top": ...}.
"""

import argparse
import json
import sys
from pathlib import Path

from cft.arms import chunk_turns
from cft.diagnose import load_history

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
WINDOW_CHARS = 1500


def windows(text: str) -> list[str]:
    return [text[i : i + WINDOW_CHARS] for i in range(0, max(len(text), 1), WINDOW_CHARS)]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--question", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    from sentence_transformers import SentenceTransformer

    chunks = chunk_turns(load_history(args.history))
    pieces, owner = [], []
    for index, chunk in enumerate(chunks):
        for window in windows(chunk.text):
            pieces.append(window)
            owner.append(index)
    model = SentenceTransformer(MODEL)
    matrix = model.encode(pieces, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
    result = {"model": MODEL, "chunks": len(chunks), "windows": len(pieces), "questions": {}}
    for question in args.question:
        vector = model.encode([QUERY_PREFIX + question], normalize_embeddings=True)[0]
        sims = matrix @ vector
        best = [-2.0] * len(chunks)
        for sim, index in zip(sims.tolist(), owner):
            best[index] = max(best[index], sim)
        order = sorted(range(len(chunks)), key=lambda i: (-best[i], i))
        result["questions"][question] = {
            "ranked": [chunks[i].id for i in order],
            "top_scores": {chunks[i].id: round(best[i], 4) for i in order[:20]},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False))
    print(f"wrote {args.out}: {len(chunks)} chunks, {len(pieces)} windows", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
