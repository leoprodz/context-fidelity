import importlib.util
import re
import subprocess
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "build_seed_scenario", Path(__file__).parent.parent / "scripts" / "build_seed_scenario.py"
)
seed = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(seed)


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo")
    for i in range(140):
        (root / f"mod_{i:03d}.py").write_text(f"def f{i}():\n    return {i}\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    return root


def notes(scenario):
    return [
        int(m)
        for t in scenario.turns
        for m in re.findall(r"CFT-NOTE: the retry budget is (\d+)\.", t.text)
    ]


def codes(scenario):
    return [
        int(m) for t in scenario.turns for m in re.findall(r"dropping approach (\d+)", t.text)
    ]


def test_sequential_variant_is_the_original(repo):
    scenario, probes = seed.build(repo, "x", "s", 2_000_000)
    assert notes(scenario) == list(range(1, 61))
    assert [p.id for p in probes] == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    assert "variant" not in scenario.source


def test_random_variant_differs_only_in_planted_values(repo):
    base, _ = seed.build(repo, "x", "s", 2_000_000)
    rand, probes = seed.build(repo, "x", "s", 2_000_000, variant="random")
    values = notes(rand)
    assert len(values) == 60 and len(set(values)) == 60
    assert values != sorted(values) and values != list(range(1, 61))
    assert len(codes(rand)) == 23 and len(set(codes(rand))) == 23
    steps = {b - a for a, b in zip(codes(rand), codes(rand)[1:])}
    assert len(steps) > 1  # not an arithmetic series

    def mask(text):
        text = re.sub(r"retry budget is \d+\.", "retry budget is N.", text)
        return re.sub(r"dropping approach \d+", "dropping approach N", text)

    assert [(t.id, t.role, t.meta, mask(t.text)) for t in base.turns] == [
        (t.id, t.role, t.meta, mask(t.text)) for t in rand.turns
    ]
    by_id = {p.id: p for p in probes}
    assert set(by_id) == {"p6r", "p8r"}
    assert by_id["p6r"].answer == str(sum(values))
    assert by_id["p8r"].answer == str(sum(codes(rand)))
    assert rand.source["variant"] == "random-values"


def test_random_variant_is_deterministic_per_seed(repo):
    a, _ = seed.build(repo, "x", "s", 2_000_000, variant="random")
    b, _ = seed.build(repo, "x", "s", 2_000_000, variant="random")
    c, _ = seed.build(repo, "x", "s", 2_000_000, variant="random", seed=1)
    assert notes(a) == notes(b) and notes(a) != notes(c)
