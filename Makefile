.PHONY: check lint test docker-check smoke-api reproduce diagnose-example locate-example results

check: lint test

lint:
	ruff check .

test:
	pytest -q

docker-check:
	docker build -t cft-check .
	docker run --rm cft-check

smoke-api:
	python3 scripts/smoke_api.py

# Smallest honest reproduction: the two random-value probes, arms A/B/C at 64K, 1 repeat.
reproduce:
	bash scripts/reproduce.sh

# One `diagnose` run (probe p6r, 2 repeats) on the bundled history.
diagnose-example:
	bash scripts/diagnose_example.sh

# Two `locate` runs (pinpoint, then spread) while Savant is free; writes docs/locate-example.txt.
locate-example:
	bash scripts/locate_example.sh

# Regenerate RESULTS.md from results/**/results.json (no hand-typed numbers).
results:
	PYTHONPATH=src python3 scripts/make_results.py
