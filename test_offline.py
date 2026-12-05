"""Offline tests for the Interview Prep Coach graph.

Run:  python test_offline.py        (no API key and no internet needed)

The two functions that talk to the model (ask_model, ask_text) are replaced
with fakes, so every route of the real graph can be tested for free.
"""
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "not-used-in-tests")

import interview_prep_graph as ipg  # noqa: E402
from interview_prep_graph import (  # noqa: E402
    CoachReport,
    InterviewState,
    PrepNotes,
    RoleProfile,
)

GOOD_BACKGROUND = "Three years of SQL and Python reporting work at a retail company."


@contextmanager
def fake_model(technical=8, behavioral=8):
    """Replace the model calls. Yields the list of calls made."""
    calls = []
    scores = {"technical": technical, "behavioral": behavioral}

    def fake_ask_model(schema, system, human):
        calls.append(schema.__name__)
        if schema is RoleProfile:
            return RoleProfile(
                role_title="Data Analyst", seniority="mid", key_skills=["SQL"],
                strengths=["SQL"], gaps=["dbt"], summary="Solid fit.",
            )
        if schema is CoachReport:
            area = next(a for a in ("technical", "behavioral") if f"AREA: {a}" in system)
            return CoachReport(
                area=area, readiness=scores[area],
                sample_questions=["Q1"], prep_actions=["A1"], tip="T",
            )
        if schema is PrepNotes:
            area = next(a for a in ("company", "questions") if f"AREA: {a}" in system)
            return PrepNotes(area=area, main_points=["P1"], tips=["T1"])
        raise AssertionError(f"unexpected schema {schema}")

    def fake_ask_text(system, human):
        calls.append("text")
        return "LIGHT PLAN" if "PLAN TYPE: LIGHT" in system else "INTENSIVE PLAN"

    with patch.object(ipg, "ask_model", fake_ask_model), patch.object(ipg, "ask_text", fake_ask_text):
        yield calls


def run(role="Data Analyst", background=GOOD_BACKGROUND, days=10, interview_type="mixed", company="Acme"):
    return ipg.run_interview_prep(role, background, days, interview_type, company)


def state(**overrides):
    values = dict(role="Data Analyst", background=GOOD_BACKGROUND, days_until_interview=10)
    values.update(overrides)
    return InterviewState(**values)


# --- Pure functions ---------------------------------------------------------
def test_validate_accepts_good_input():
    update = ipg.validate_input(state())
    assert update["input_error"] == ""


def test_validate_rejects_bad_input():
    assert "role" in ipg.validate_input(state(role=""))["input_error"]
    assert "background" in ipg.validate_input(state(background="hi"))["input_error"]
    assert "past" in ipg.validate_input(state(days_until_interview=-1))["input_error"]
    assert "more than" in ipg.validate_input(state(days_until_interview=500))["input_error"]
    assert "Interview type" in ipg.validate_input(state(interview_type="chat"))["input_error"]


def test_validate_normalizes_interview_type():
    assert ipg.validate_input(state(interview_type="  Technical "))["interview_type"] == "technical"


def test_validation_routing():
    assert ipg.route_after_validation(state(input_error="x")) == "fix_inputs"
    assert ipg.route_after_validation(state()) == "understand_role"


def test_coach_routing_by_interview_type():
    assert ipg.route_to_coaches(state(interview_type="technical")) == [
        "technical_coach", "company_coach", "questions_coach"]
    assert ipg.route_to_coaches(state(interview_type="behavioral")) == [
        "behavioral_coach", "company_coach", "questions_coach"]
    assert ipg.route_to_coaches(state(interview_type="mixed")) == ipg.ALL_COACHES


def test_readiness_is_clamped():
    make = lambda n: CoachReport(area="x", readiness=n, sample_questions=[], prep_actions=[], tip="")
    assert make(15).readiness == 10
    assert make(0).readiness == 1
    assert make(6).readiness == 6


def test_choose_prep_level():
    assert ipg.choose_prep_level(10, [9, 8])[0] == "light"
    assert ipg.choose_prep_level(10, [9, 3])[0] == "intensive"   # one weak area
    assert ipg.choose_prep_level(10, [5, 5])[0] == "intensive"   # low average
    assert ipg.choose_prep_level(2, [7, 7])[0] == "intensive"    # time pressure
    assert ipg.choose_prep_level(2, [9, 9])[0] == "light"        # ready AND short on time
    assert ipg.choose_prep_level(5, [])[0] == "intensive"        # no scores


def test_schedule_hint():
    assert "TODAY" in ipg.schedule_hint(0)
    assert "5 day" in ipg.schedule_hint(5)
    assert "2 week" in ipg.schedule_hint(14)
    assert "4-phase" in ipg.schedule_hint(60)


# --- Whole graph with a fake model -------------------------------------------
def test_bad_input_skips_the_model():
    with fake_model() as calls:
        result = run(role="")
    assert calls == [], "the model must not be called for invalid input"
    assert "role" in result["final_plan"]
    assert any("fix_inputs" in m for m in result["messages"])


def test_strong_candidate_gets_light_plan():
    with fake_model(technical=9, behavioral=8) as calls:
        result = run(days=10)
    assert result["prep_level"] == "light"
    assert result["final_plan"] == "LIGHT PLAN"
    assert len(calls) == 6  # 1 profile + 2 skill coaches + 2 notes coaches + 1 plan


def test_weak_candidate_gets_intensive_plan():
    with fake_model(technical=4, behavioral=3):
        result = run(days=10)
    assert result["prep_level"] == "intensive"
    assert result["final_plan"] == "INTENSIVE PLAN"


def test_short_time_forces_intensive_plan():
    with fake_model(technical=7, behavioral=7):
        result = run(days=2)
    assert result["prep_level"] == "intensive"


def test_all_four_coaches_run_for_mixed():
    with fake_model():
        result = run(interview_type="mixed")
    for key in ("technical_report", "behavioral_report", "company_report", "questions_report"):
        assert result.get(key) is not None, key
    assert sum("_coach:" in m for m in result["messages"]) == 4


def test_technical_only_skips_behavioral_coach():
    with fake_model():
        result = run(interview_type="technical")
    assert result.get("behavioral_report") is None
    assert not any("behavioral_coach" in m for m in result["messages"])
    assert result["technical_report"] is not None


def test_render_report_contents():
    with fake_model(technical=4, behavioral=3):
        result = run(days=10)
    report = ipg.render_report(result)
    assert "INTENSIVE" in report and "## Readiness" in report and "INTENSIVE PLAN" in report
    assert "fix your input" in ipg.render_report({"input_error": "x", "final_plan": "y"})


def test_graph_exports_mermaid():
    diagram = ipg.app.get_graph().draw_mermaid()
    for node in ("validate_input", "decide_prep_level", "light_practice_plan", "intensive_prep_plan"):
        assert node in diagram, node


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
