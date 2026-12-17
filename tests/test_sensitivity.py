"""The decision-level review gate."""

from __future__ import annotations

from conftest import make_profile

from titling.sensitivity import ReviewPolicy, apply_review_gate
from titling.title_engine import decide

STAFF = {
    "programming": "expert",
    "system_design": "expert",
    "stakeholder_communication": "competent",
    "leadership_mentoring": "competent",
}


def gated(profile, ladders, policy=ReviewPolicy()):
    decisions = apply_review_gate(profile, decide(profile, ladders), ladders, policy)
    return {d.discipline: d for d in decisions}


def test_certain_ratings_are_assigned_without_review(ladders):
    decision = gated(make_profile(STAFF), ladders)["engineering"]
    assert decision.title == "Staff Engineer"
    assert not decision.needs_review
    assert decision.alternative_titles == []


def test_one_shaky_rating_that_decides_the_title_forces_review(ladders):
    """Three ratings near 97%, one at 52%. The average looks safe at 86%, but
    Staff Engineer hinges on the shaky one."""
    profile = make_profile(
        STAFF,
        probabilities={
            "programming": {"expert": 0.98, "competent": 0.02},
            "system_design": {"expert": 0.96, "competent": 0.04},
            "stakeholder_communication": {"competent": 0.97, "novice": 0.03},
            "leadership_mentoring": {"competent": 0.52, "novice": 0.44, "expert": 0.04},
        },
    )
    decision = gated(profile, ladders)["engineering"]
    assert decision.title == "Staff Engineer"
    assert decision.needs_review
    assert decision.alternative_titles == ["Engineer"]
    assert decision.review_reasons == [
        "leadership_mentoring could be novice (p=0.44), which would give Engineer"
    ]


def test_a_shaky_rating_that_cannot_change_the_title_does_not_force_review(ladders):
    """data_analysis is not used by any engineering rung, so its uncertainty is
    irrelevant to the engineering title."""
    profile = make_profile(
        {**STAFF, "data_analysis": "competent"},
        probabilities={"data_analysis": {"competent": 0.5, "novice": 0.5}},
    )
    assert not gated(profile, ladders)["engineering"].needs_review


def test_uncertainty_is_judged_per_discipline(ladders):
    """The same shaky rating matters for one title and not for the other."""
    profile = make_profile(
        {**STAFF, "product_strategy": "competent", "data_analysis": "novice"},
        probabilities={"stakeholder_communication": {"competent": 0.6, "expert": 0.4}},
    )
    decisions = gated(profile, ladders)
    # Communication at expert would not lift Staff to Principal: system design
    # and leadership still block it.
    assert not decisions["engineering"].needs_review
    assert not decisions["product_management"].needs_review

    harder = make_profile(
        {**STAFF, "product_strategy": "competent", "data_analysis": "novice"},
        probabilities={"stakeholder_communication": {"competent": 0.6, "novice": 0.4}},
    )
    decisions = gated(harder, ladders)
    assert decisions["engineering"].needs_review  # would drop below Staff
    assert not decisions["product_management"].needs_review  # PM-2 only needs novice


def test_a_core_skill_that_may_be_unrateable_forces_review(ladders):
    profile = make_profile(STAFF, sufficiency={"system_design": 0.6})
    decision = gated(profile, ladders)["engineering"]
    assert decision.needs_review
    assert any("system_design may not have enough evidence" in r for r in decision.review_reasons)


def test_an_unrated_narrative_that_may_be_rateable_is_reported(ladders):
    profile = make_profile(
        {"programming": "expert"}, unrateable=("system_design",), sufficiency={"system_design": 0.45}
    )
    decision = gated(profile, ladders)["engineering"]
    assert decision.title is None
    assert decision.needs_review
    assert decision.alternative_titles  # a title would be assigned if it were rated


def test_a_stricter_policy_sends_more_to_review(ladders):
    profile = make_profile(
        STAFF, probabilities={"leadership_mentoring": {"competent": 0.85, "novice": 0.15}}
    )
    assert not gated(profile, ladders, ReviewPolicy(alternative_level=0.25))["engineering"].needs_review
    assert gated(profile, ladders, ReviewPolicy(alternative_level=0.10))["engineering"].needs_review
