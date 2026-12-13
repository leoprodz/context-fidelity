#!/bin/bash
# usage: run.sh p10|p6r   (cwd repo root). Pricing guard first. Output = verbatim terminal output.
cd "$(dirname "$0")/../.."
name=$1
curl -sL https://docs.subq.ai/markdown/using-the-api/models.md | grep -A20 '## SubQ Savant 1.4' | grep -q 'Text input (Free)' || { echo "PRICING GUARD FAILED"; exit 3; }
eval "flags=( $(cat results/diagnose-final/$name.flags) )"
PYTHONPATH=src scripts/with_key.sh python3 -m cft diagnose "${flags[@]}" --window 64000 --repeats ${REPEATS:-3} --out results/diagnose-final/$name > results/diagnose-final/$name.out 2> results/diagnose-final/$name.err
echo "exit $?" >> results/diagnose-final/$name.exit
