# Fair short-context arms (rolling summary, hybrid search)

`docs/arms2-table.md` holds the measured table. The code:

- `src/cft/rolling.py`: a rolling summary. Each step sees the running summary plus the next piece only, so no request is larger than the 64,000-token window. The final view is the summary plus the most recent turns that fit.
- `src/cft/arms.py`: `hybrid_arm`, BM25 and embedding ranks fused with reciprocal rank fusion (k = 60), same chunks and same 64,000 budget as the BM25 arm.
- `scripts/embed_rank.py`: the embedding step (BAAI/bge-small-en-v1.5, run with `uv run --no-project --with sentence-transformers`; the core stays standard library only).
- `scripts/run_arms2.py`, `scripts/make_arms2_table.py`: the runner and the table. `tests/test_arms2.py` tests them offline with a fake client.

Steps to reproduce are in the README section "Does a short-context method do the same job?".
