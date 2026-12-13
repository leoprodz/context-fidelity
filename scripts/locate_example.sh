#!/usr/bin/env bash
# Two real `locate` runs, only while Savant is listed as Free (the tool re-checks before every batch).
#   A: PINPOINT  - bundled history plus one early house-rule turn.
#   B: SPREAD    - bundled probe p6 (a sum over notes scattered through the session).
# Verbatim terminal output goes to docs/locate-example.txt; JSON and call logs to results/locate-example/.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -z "${SUBQ_API_KEY:-}" ]; then
  echo "SUBQ_API_KEY is not set. Export your SubQ API key first." >&2
  exit 1
fi
export PYTHONPATH=src
out="results/locate-example"
mkdir -p "$out" docs
: > docs/locate-example.txt

run() { # label, then the command
  local label="$1"; shift
  { echo "# $label"; printf '$'; printf ' %q' "$@"; echo; scripts/with_key.sh "$@"; echo; } 2>&1 | tee -a docs/locate-example.txt
}

flags=$(python3 scripts/make_locate_case.py "$out/pinpoint-history")
eval "set -- $flags"
run "Run A: pinpoint (bundled history + one early house-rule turn), 64K window" \
  python3 -m cft locate "$@" --window 64000 --policy both --repeats 2 --max-calls 60 --require-free --out "$out/pinpoint"

flags=$(python3 scripts/export_history.py scenarios/repo-001 p6 "$out/spread-history")
eval "set -- $flags"
run "Run B: spread (bundled probe p6), 64K window, 24 calls" \
  python3 -m cft locate "$@" --window 64000 --policy retrieval --repeats 2 --max-calls 24 --require-free --out "$out/spread"
