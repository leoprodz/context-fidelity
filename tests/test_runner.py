import importlib.util
import json
from pathlib import Path

import pytest

from cft.probe import Probe, save_probes
from cft.scenario import Scenario, Turn

ROOT = Path(__file__).parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def files(tmp_path):
    turns = [Turn(id=f"t{i:04d}", role="user", text=f"note {i} " + "x " * 300) for i in range(8)]
    scenario = Scenario(id="s", family="f", source={}, turns=turns, constraints=[])
    scenario.save(tmp_path / "scenario.json")
    probe = Probe("q1", "s", "aggregation", "how many?", "42", ["t0000"], 0, ["42"], [])
    save_probes([probe], tmp_path / "probes.json")
    return tmp_path


def test_runner_records_outcomes_and_repeats(files, monkeypatch, tmp_path):
    run = load("run_experiment")
    answers = iter(["The total is 11,914 and 42", "", "I think 7", "cut", "42"])
    seen = []

    def fake_chat(model, messages, max_tokens=0, reasoning_effort=None):
        seen.append(max_tokens)
        text = next(answers)
        return {
            "text": text,
            "finish_reason": "length" if text == "cut" else "stop",
            "usage": {"prompt_tokens": 9},
            "seconds": 0.1,
        }

    monkeypatch.setattr(run, "chat", fake_chat)
    out = tmp_path / "out"
    code = run.main(
        ["--scenario", str(files / "scenario.json"), "--probes", str(files / "probes.json"),
         "--arms", "A", "--repeats", "5", "--max-tokens", "777", "--out", str(out),
         "--skip-pricing-check"]
    )  # fmt: skip
    assert code == 0
    records = json.loads((out / "results.json").read_text())
    assert [r["outcome"] for r in records] == ["pass", "empty", "fail", "empty", "pass"]
    assert [r["repeat"] for r in records] == [1, 2, 3, 4, 5]
    assert set(seen) == {777} and records[0]["max_tokens"] == 777
    table = (out / "RESULTS.md").read_text()
    assert "empty: output budget" in table and "2/5" in table


def test_runner_stops_when_savant_is_not_free(files, monkeypatch, capsys):
    run = load("run_experiment")
    monkeypatch.setattr(run, "savant_is_free", lambda: False)
    monkeypatch.setattr(run, "chat", lambda *a, **k: pytest.fail("must not call the model"))
    code = run.main(["--scenario", str(files / "scenario.json"), "--probes", str(files / "probes.json")])
    assert code == 3 and "no longer listed as free" in capsys.readouterr().err


def test_results_are_generated_from_json_and_rescored(tmp_path):
    make = load("make_results")
    probes = {("repo-001", "p8"): Probe("p8", "repo-001", "aggregation", "q", "11914", [], 0, ["11914"], [])}
    directory = tmp_path / "unit-test-dir"
    directory.mkdir()
    (directory / "results.json").write_text(
        json.dumps(
            [
                {"probe": "p8", "arm": "A", "answer": "11,914", "correct": False,
                 "usage": {"prompt_tokens": 5}, "seconds": 1.0},
                {"probe": "p8", "arm": "A", "answer": "", "correct": False,
                 "usage": {}, "seconds": 2.0},
                {"probe": "p8", "arm": "A", "error": "HTTP 500"},
            ]
        )
    )  # fmt: skip
    records = make.load_records(directory, probes)
    assert [r["outcome"] for r in records] == ["pass", "empty"]  # comma answer re-scored as pass
    assert make.answer_value(records[0], "11914") == "11914"
    assert make.answer_value(records[1], "11914") == "empty"
    assert make.frac(make.counts(records)) == "1/2 (1 empty)"
