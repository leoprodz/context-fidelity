#!/usr/bin/env bash
# `diagnose` on the bundled history: probe p6r (random planted values), 64K window, 2 repeats.
# The output is the terminal output only; nothing in docs/ is overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${SUBQ_API_KEY:-}" ]; then
  echo "SUBQ_API_KEY is not set. Export your SubQ API key first." >&2
  exit 1
fi

out="results/diagnose-example"
export PYTHONPATH=src
flags=$(python3 scripts/export_history.py scenarios/repo-001r p6r "$out/history-p6r")
eval "set -- $flags"
python3 -m cft diagnose "$@" --window 64000 --repeats 2 --out "$out/p6r"
