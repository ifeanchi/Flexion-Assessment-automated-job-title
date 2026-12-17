"""Decision-level review gate.

Per-skill confidence does not tell you whether a title is safe to assign. A
person can have four ratings at 95%+ and one at 52%, and if the title hinges on
that one, the decision is a coin flip that an average would hide.

So the gate asks the question that matters: if one uncertain rating were
replaced by a plausible alternative, would the title change? Because stage 2 is
deterministic and cheap, we simply re-run it for each alternative.

Limit: this tests one skill at a time. Two ratings that are each individually
safe but jointly decisive are not caught.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schemas import (
    LEVELS,
    AssessmentStatus,
    DecisionStatus,
    Level,
    SkillAssessment,
    SkillProfile,
    TitleDecision,
)
from .title_engine import Discipline, Ladders


@dataclass(frozen=True)
class ReviewPolicy:
    # A level other than the predicted one counts as plausible at or above this
    # calibrated probability. Lower means more cases go to review.
    alternative_level: float = 0.25
    # A rated narrative might really be unrateable below this sufficiency.
    sufficiency_high: float = 0.75
    # An unrated narrative might really be rateable above this sufficiency.
    sufficiency_low: float = 0.25


def plausible_alternatives(
    a: SkillAssessment, policy: ReviewPolicy
) -> list[tuple[Level | None, str]]:
    """Other states this rating could plausibly be in. None means unrated."""
    if a.status is AssessmentStatus.NOT_ASSESSED or a.probabilities is None:
        return []
    out: list[tuple[Level | None, str]] = []
    sufficiency = 1.0 if a.sufficiency is None else a.sufficiency
    if a.status is AssessmentStatus.ASSESSED:
        for level in LEVELS:
            p = a.probabilities.get(level, 0.0)
            if level is not a.level and p >= policy.alternative_level:
                out.append((level, f"{a.skill_id} could be {level.value} (p={p:.2f})"))
        if sufficiency < policy.sufficiency_high:
            out.append((None, f"{a.skill_id} may not have enough evidence to rate (p={1 - sufficiency:.2f})"))
    elif sufficiency > policy.sufficiency_low:
        best = max(LEVELS, key=lambda lv: a.probabilities.get(lv, 0.0))
        out.append((best, f"{a.skill_id} may be rateable as {best.value} (p={sufficiency:.2f})"))
    return out


def _outcome(d: Discipline, levels: dict[str, Level]) -> str | None:
    rung = d.title_for(levels)
    return rung.name if rung else None


def apply_review_gate(
    profile: SkillProfile,
    decisions: list[TitleDecision],
    ladders: Ladders,
    policy: ReviewPolicy = ReviewPolicy(),
) -> list[TitleDecision]:
    base_levels = profile.levels()
    gated = []
    for decision in decisions:
        d = ladders.disciplines[decision.discipline]
        base = _outcome(d, base_levels)
        reasons = list(decision.review_reasons)
        alternatives: list[str] = []
        for skill_id in d.skills:
            a = profile.get(skill_id)
            if a is None:
                continue
            for state, why in plausible_alternatives(a, policy):
                levels = dict(base_levels)
                if state is None:
                    levels.pop(skill_id, None)
                else:
                    levels[skill_id] = state
                outcome = _outcome(d, levels)
                if outcome != base:
                    shown = outcome or "no title"
                    reasons.append(f"{why}, which would give {shown}")
                    if outcome and outcome not in alternatives:
                        alternatives.append(outcome)
        needs_review = bool(reasons) or decision.status is DecisionStatus.INSUFFICIENT_EVIDENCE
        gated.append(
            decision.model_copy(
                update={
                    "needs_review": needs_review,
                    "review_reasons": reasons,
                    "alternative_titles": alternatives,
                }
            )
        )
    return gated
