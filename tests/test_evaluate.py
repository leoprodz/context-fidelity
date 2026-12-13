from cft.evaluate import evaluate, exact_number_check, parse_judge
from cft.probe import Probe


def _probe(answer="42"):
    return Probe(
        id="p1",
        scenario_id="s",
        kind="aggregation",
        question="how many?",
        answer=answer,
        evidence_turn_ids=["t0001"],
    )


def test_exact_number_check():
    probe = _probe("42")
    assert exact_number_check(probe, "read 42 files") is True
    assert exact_number_check(probe, "read 41 files") is False
    assert exact_number_check(_probe("no number"), "x") is None


def test_parse_judge():
    assert parse_judge("YES\nnothing missing") == (True, "nothing missing")
    assert parse_judge("NO\nmissing the exact number")[0] is False
    assert parse_judge("Yes, it matches.")[0] is True


def test_evaluate_combines_exact_and_judge():
    probe = _probe("42")
    result = evaluate(probe, "42 files", judge=lambda messages: "YES\n")
    assert result["correct"] is True
    result = evaluate(probe, "43 files", judge=lambda messages: "YES\n")
    assert result["correct"] is False
    result = evaluate(probe, "42 files", judge=lambda messages: "NO\nmissing a citation")
    assert result["correct"] is False


def test_thousands_separators_match():
    probe = _probe("11914")
    assert exact_number_check(probe, "The total is 11,914.") is True
    assert exact_number_check(probe, "11,914 or 11914") is True
    assert exact_number_check(probe, "11,915") is False
    assert exact_number_check(_probe("1830"), "18,300") is False
    assert exact_number_check(_probe("1830"), "1,830.00") is True


def test_must_contain_number_ignores_separators_and_requires_whole_number():
    probe = _probe("11914")
    probe.must_contain = ["11914"]
    assert evaluate(probe, "Total: 11,914", judge=lambda m: "NO")["correct"] is True
    assert evaluate(probe, "Total: 119140", judge=lambda m: "YES")["correct"] is False


def test_forbidden_message_is_english():
    probe = _probe("42")
    probe.must_not_contain = ["bad idea"]
    result = evaluate(probe, "42 is a bad idea", judge=lambda m: "YES")
    assert result["correct"] is False and "forbidden: bad idea" in result["missing"]


def test_classify_separates_empty_from_wrong():
    from cft.evaluate import OUTCOME_EMPTY, OUTCOME_FAIL, OUTCOME_PASS, classify

    assert classify(True, "42") == OUTCOME_PASS
    assert classify(True, "42", "length") == OUTCOME_PASS
    assert classify(False, "I think 41") == OUTCOME_FAIL
    assert classify(False, "") == OUTCOME_EMPTY
    assert classify(False, "  \n") == OUTCOME_EMPTY
    assert classify(False, "partial reasoning", "length") == OUTCOME_EMPTY
