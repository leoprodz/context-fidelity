from cft.arms import bm25_rank, chunk_turns, pack_recent, rag_arm
from cft.probe import Probe
from cft.scenario import Scenario, Turn


def _scenario(n=40):
    turns = [
        Turn(id=f"t{i:04d}", role="user" if i % 2 else "assistant", text=f"contenido {i} " * 50)
        for i in range(1, n + 1)
    ]
    return Scenario(id="s", family="test", source={}, turns=turns, constraints=[])


def test_pack_recent_respects_budget():
    scenario = _scenario()
    picked = pack_recent(scenario.turns, budget=2000)
    assert 0 < len(picked) <= len(scenario.turns)
    assert picked == scenario.turns[-len(picked):]


def test_chunks_cover_turns():
    scenario = _scenario(6)
    chunks = chunk_turns(scenario.turns, max_tokens=60)
    assert len(chunks) > len(scenario.turns)
    assert {c.turn_id for c in chunks} == {t.id for t in scenario.turns}


def test_bm25_prefers_relevant_chunk():
    scenario = _scenario(20)
    scenario.turns[7].text = "the validation middleware breaks the error messages " * 20
    chunks = chunk_turns(scenario.turns, max_tokens=200)
    ranked = bm25_rank(chunks, "validation middleware")
    assert ranked[0].turn_id == scenario.turns[7].id


def test_rag_arm_includes_question():
    scenario = _scenario(10)
    probe = Probe(
        id="p1",
        scenario_id="s",
        kind="provenance",
        question="what did we say about the middleware?",
        answer="x",
        evidence_turn_ids=["t0001"],
    )
    messages = rag_arm(scenario, probe, budget=500)
    assert "what did we say about the middleware?" in messages[-1]["content"]
