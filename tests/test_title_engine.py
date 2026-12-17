"""Stage 2 rules, tested with hand-made profiles and no model."""

from __future__ import annotations

from dataclasses import replace

from conftest import make_profile

from titling.schemas import DecisionStatus, Level
from titling.title_engine import Ladders, Rung, decide, validate_ladders


def by_discipline(profile, ladders):
    return {d.discipline: d for d in decide(profile, ladders)}


def test_shipped_config_is_valid(ladders, taxonomy):
    assert validate_ladders(ladders, taxonomy) == []


def test_lint_rejects_a_ladder_that_is_not_nested(ladders, taxonomy):
    eng = ladders.disciplines["engineering"]
    # A senior rung that no longer requires the programming level of the rung
    # below it: someone could be "Senior" without qualifying as "Engineer".
    broken_rung = Rung(id="ENG-3", name="Senior Engineer", all_of={"system_design": Level.EXPERT})
    broken = replace(eng, rungs=(*eng.rungs[:2], broken_rung, *eng.rungs[3:]))
    problems = validate_ladders(Ladders("x", {"engineering": broken}), taxonomy)
    assert any("ENG-3 can be met without ENG-2" in p for p in problems)


def test_lint_rejects_unknown_skills(ladders, taxonomy):
    eng = ladders.disciplines["engineering"]
    broken = replace(eng, skills=(*eng.skills, "juggling"))
    problems = validate_ladders(Ladders("x", {"engineering": broken}), taxonomy)
    assert any("juggling" in p for p in problems)


def test_senior_engineer_and_what_blocks_staff(ladders):
    profile = make_profile(
        {
            "programming": "master",
            "system_design": "expert",
            "testing_quality": "competent",
            "stakeholder_communication": "competent",
            "leadership_mentoring": "novice",
        }
    )
    decision = by_discipline(profile, ladders)["engineering"]
    assert decision.status is DecisionStatus.ASSIGNED
    assert decision.title == "Senior Engineer"
    assert decision.matched_rule == "ENG-3"
    assert decision.next_title == "Staff Engineer"
    assert decision.unmet_for_next == ["leadership_mentoring: needs competent, rated novice"]


def test_strength_in_one_skill_does_not_compensate_for_a_missing_requirement(ladders):
    profile = make_profile({"programming": "master", "system_design": "novice"})
    assert by_discipline(profile, ladders)["engineering"].title == "Engineer"


def test_a_title_is_assigned_for_every_discipline_that_applies(ladders):
    profile = make_profile(
        {
            "programming": "expert",
            "system_design": "expert",
            "leadership_mentoring": "expert",
            "stakeholder_communication": "expert",
            "product_strategy": "competent",
            "user_research": "expert",
        }
    )
    decisions = by_discipline(profile, ladders)
    assert set(decisions) == {"engineering", "product_management"}
    assert decisions["engineering"].title == "Staff Engineer"
    assert decisions["product_management"].title == "Product Manager"


def test_disciplines_the_person_did_not_write_about_are_left_out(ladders):
    profile = make_profile({"visual_design": "competent", "interaction_design": "competent"})
    assert set(by_discipline(profile, ladders)) == {"design"}


def test_shared_skills_alone_do_not_make_a_discipline_apply(ladders):
    profile = make_profile({"stakeholder_communication": "master", "leadership_mentoring": "master"})
    assert decide(profile, ladders) == []


def test_missing_core_skill_is_insufficient_evidence_not_a_low_title(ladders):
    profile = make_profile({"programming": "expert"})
    decision = by_discipline(profile, ladders)["engineering"]
    assert decision.status is DecisionStatus.INSUFFICIENT_EVIDENCE
    assert decision.title is None
    assert decision.needs_review
    assert "system_design: no narrative submitted" in decision.review_reasons


def test_unrateable_core_skill_is_not_treated_as_novice(ladders):
    rated_novice = make_profile({"programming": "expert", "system_design": "novice"})
    unrateable = make_profile({"programming": "expert"}, unrateable=("system_design",))
    assert by_discipline(rated_novice, ladders)["engineering"].title == "Engineer"
    decision = by_discipline(unrateable, ladders)["engineering"]
    assert decision.status is DecisionStatus.INSUFFICIENT_EVIDENCE
    assert "system_design: narrative does not contain enough evidence to rate" in decision.review_reasons


def test_minimum_number_of_rated_skills(ladders):
    profile = make_profile({"product_strategy": "expert", "stakeholder_communication": "expert"})
    decision = by_discipline(profile, ladders)["product_management"]
    assert decision.status is DecisionStatus.INSUFFICIENT_EVIDENCE
    assert "only 2 of the required 3 skills are rated" in decision.review_reasons


def test_any_of_accepts_either_route(ladders):
    base = {"programming": "expert", "system_design": "competent"}
    via_testing = make_profile({**base, "testing_quality": "competent"})
    via_leadership = make_profile({**base, "leadership_mentoring": "competent"})
    neither = make_profile({**base, "data_analysis": "master"})
    assert by_discipline(via_testing, ladders)["engineering"].title == "Senior Engineer"
    assert by_discipline(via_leadership, ladders)["engineering"].title == "Senior Engineer"
    assert by_discipline(neither, ladders)["engineering"].title == "Engineer"


def test_top_of_the_ladder_has_no_next_title(ladders):
    profile = make_profile(
        {
            "programming": "master",
            "system_design": "master",
            "leadership_mentoring": "master",
            "stakeholder_communication": "master",
        }
    )
    decision = by_discipline(profile, ladders)["engineering"]
    assert decision.title == "Principal Engineer"
    assert decision.next_title is None
    assert decision.unmet_for_next == []
