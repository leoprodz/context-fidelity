"""One real call to the SubQ API. Never prints the key."""

import json
import os
import sys
import urllib.request


def main() -> None:
    key = os.environ.get("SUBQ_API_KEY")
    if not key:
        sys.exit("SUBQ_API_KEY is not set")
    req = urllib.request.Request(
        "https://api.subq.ai/v1/models",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        data = json.load(response)
    ids = [model["id"] for model in data.get("data", [])]
    print("SubQ API OK. Models:", ", ".join(ids))


if __name__ == "__main__":
    main()
