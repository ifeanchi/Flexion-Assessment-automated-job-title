"""Properties that must hold for every possible skill profile.

Hypothesis generates the profiles. These are the tests that let someone edit
ladders.yaml with confidence: whatever the rules say, a better profile can never
produce a worse title.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from titling.schemas import LEVELS
from titling.taxonomy import load_taxonomy
from titling.title_engine import load_ladders

LADDERS = load_ladders(load_taxonomy())
DISCIPLINES = list(LADDERS.disciplines.values())
ALL_SKILLS = sorted({s for d in DISCIPLINES for s in d.skills})

profiles = st.fixed_dictionaries({}, optional={s: st.sampled_from(LEVELS) for s in ALL_SKILLS})


def rung_index(discipline, levels) -> int:
    """-1 when not eligible, otherwise the position on the ladder."""
    rung = discipline.title_for(levels)
    return -1 if rung is None else discipline.rungs.index(rung)


@settings(max_examples=500)
@given(levels=profiles, skill=st.sampled_from(ALL_SKILLS), data=st.data())
def test_raising_a_skill_never_lowers_a_title(levels, skill, data):
    current = levels.get(skill)
    floor = 0 if current is None else current.rank
    improved = {**levels, skill: data.draw(st.sampled_from(LEVELS[floor:]))}
    for d in DISCIPLINES:
        assert rung_index(d, improved) >= rung_index(d, levels)


@settings(max_examples=300)
@given(levels=profiles)
def test_an_eligible_person_always_gets_a_title(levels):
    for d in DISCIPLINES:
        if d.eligible(levels):
            assert d.title_for(levels) is not None


@settings(max_examples=300)
@given(levels=profiles)
def test_skills_outside_a_discipline_do_not_affect_its_title(levels):
    for d in DISCIPLINES:
        inside = {s: lv for s, lv in levels.items() if s in d.skills}
        assert rung_index(d, inside) == rung_index(d, levels)


@settings(max_examples=300)
@given(levels=profiles)
def test_the_assigned_rung_and_everything_below_it_are_satisfied(levels):
    for d in DISCIPLINES:
        index = rung_index(d, levels)
        if index == -1:
            continue
        for i, rung in enumerate(d.rungs):
            assert rung.satisfied(levels) == (i <= index)
