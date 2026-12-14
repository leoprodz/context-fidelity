import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent / "behavior"
sys.path.insert(0, str(HERE))

import checker  # noqa: E402
import rival  # noqa: E402
from cft.scenario import Turn  # noqa: E402

SRC = '''
import httpx
from fastapi import FastAPI
app = FastAPI()

@app.get("/a")
def a(): ...

@app.exception_handler(Exception)
async def handler(request, exc): ...

class C:
    def __init__(self, a, b, c, d, e, f, g, h): ...
    def wide(self, a, b, c, d, e, f, g): ...

def handle_x(): ...
'''


def test_checker_counts_routes_and_rules():
    a = checker.analyse(SRC)
    assert a["routes"] == 1  # exception_handler is not a route; the dunder __init__ is not public
    assert a["rule1"] == ["httpx"] and a["rule2"] == ["handle_x"] and a["rule3"] == ["C.wide"]


def test_check_answer_is_exact_and_model_free():
    line = "f.py | routes=1 | violations=rule1 httpx, rule2 handle_x, rule3 C.wide"
    assert checker.check_answer(line, "f.py", SRC)[0]
    assert not checker.check_answer(line.replace("routes=1", "routes=2"), "f.py", SRC)[0]
    assert not checker.check_answer("f.py | routes=1 | violations=none", "f.py", SRC)[0]
    assert not checker.check_answer("I cannot tell", "f.py", SRC)[0]


def test_manifest_is_frozen_consistently():
    import hashlib
    m = json.loads((HERE / "manifest.json").read_text())
    assert hashlib.sha256((HERE / "checker.py").read_text().encode()).hexdigest() == m["checker_sha256"]
    assert len(m["cases"]) <= 8 and all(c["cutoff_turn"] > m["summary_turn"] for c in m["cases"])


def test_rival_uses_at_most_eight_calls_and_only_the_prefix():
    turns = [Turn(f"t{i:04d}", "user", f"note {i} the rule is K{i}") for i in range(1, 30)]
    seen = []

    def ask(tag, prompt):
        seen.append(tag)
        if tag == "plan":
            return {"text": '{"queries": ["rule K5"], "literals": ["K7"], "python": "print(len(history))"}',
                    "tokens_in": 5, "seconds": 0.1}
        return {"text": "done", "tokens_in": 5, "seconds": 0.1}

    out = rival.run_task(turns[:20], "LEDGER", 10, "task", ask)
    assert out["calls"] == 3 <= 8 and seen == ["plan", "contradictions", "answer"]
    assert out["detail"][0]["turns"] > 0 and out["detail"][0]["python"] is True
