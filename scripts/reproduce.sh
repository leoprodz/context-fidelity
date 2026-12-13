#!/usr/bin/env bash
# Smallest honest reproduction: probes p6r and p8r (random planted values) on scenario
# repo-001r, arms A (full history), B (compaction) and C (BM25) at a 64K window, 1 repeat.
# 6 Savant calls plus 2 summaries. A passing alone is a solvability gate; B and C failing
# while A passes is the lost-context signal. One run is an observation, not a rate: the
# final table in RESULTS.md uses 3 repeats (python3 scripts/run_matrix.py).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${SUBQ_API_KEY:-}" ]; then
  echo "SUBQ_API_KEY is not set. Export your SubQ API key first." >&2
  exit 1
fi

out="results/reproduce-$(date +%Y%m%dT%H%M%S)"
PYTHONPATH=src python3 scripts/run_experiment.py \
  --scenario scenarios/repo-001r/scenario.json \
  --probes scenarios/repo-001r/probes.json \
  --probe-ids p6r,p8r \
  --arms A,B,C \
  --window 65536 \
  --repeats 1 \
  --out "$out"

echo
cat "$out/RESULTS.md"
