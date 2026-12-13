#!/bin/bash
# Run a command that needs SUBQ_API_KEY, without ever printing the key.
# The key is read from the environment only.
# usage: scripts/with_key.sh python3 -m cft diagnose ...
if [ -z "${SUBQ_API_KEY:-}" ]; then
  echo "SUBQ_API_KEY is not set. Export your SubQ API key first." >&2
  exit 1
fi
exec "$@"
