from cft.probe import span_floor
from cft.scenario import Constraint, Scenario, Turn
from cft.tokens import token_estimate, token_floor


def _scenario(turns):
    return Scenario(
        id="s1",
        family="test",
        source={},
        turns=turns,
        constraints=[Constraint(id="c1", turn_id=turns[0].id, text="rule")],
    )


def test_token_floor_is_conservative():
    text = "hello world, this is fine."
    assert token_floor(text) == 5
    assert token_floor("") == 0
    assert token_estimate(text) >= token_floor(text)


def test_span_includes_distance_between_evidence():
    turns = [
        Turn(id="t1", role="user", text="a" * 400),
        Turn(id="t2", role="assistant", text="b" * 400),
        Turn(id="t3", role="user", text="c" * 400),
    ]
    scenario = _scenario(turns)
    near = span_floor(scenario, ["t1", "t2"])
    far = span_floor(scenario, ["t1", "t3"])
    assert far > near
    # t1 begins at 0, so the far span covers t1, t2 and part of t3.
    assert far >= token_floor(turns[0].text) + token_floor(turns[1].text)
