"""The data contracts between the stages.

    narratives -> [stage 1] -> SkillAssessment* -> SkillProfile -> [stage 2] -> TitleDecision*

Stage 1 (ML) and stage 2 (rules) only meet at `SkillProfile`, so either side can
be replaced without touching the other, and a stored profile can be replayed
against a new rule version without running a model.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from . import SCHEMA_VERSION


class Level(str, Enum):
    NOVICE = "novice"
    COMPETENT = "competent"
    EXPERT = "expert"
    MASTER = "master"

    @property
    def rank(self) -> int:
        return LEVELS.index(self)


LEVELS: list[Level] = [Level.NOVICE, Level.COMPETENT, Level.EXPERT, Level.MASTER]


class AssessmentStatus(str, Enum):
    # A level was assigned.
    ASSESSED = "assessed"
    # A narrative was submitted but does not say enough to rate. This is not
    # the same as novice: "I have worked with Python" is unrated, not low.
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    # No narrative was submitted for this skill.
    NOT_ASSESSED = "not_assessed"


class Narrative(BaseModel):
    skill_id: str
    text: str = Field(min_length=1, max_length=4000)


class AssessmentRequest(BaseModel):
    person_id: str
    narratives: list[Narrative] = Field(min_length=1, max_length=60)

    @model_validator(mode="after")
    def _one_narrative_per_skill(self) -> "AssessmentRequest":
        seen: set[str] = set()
        for n in self.narratives:
            if n.skill_id in seen:
                raise ValueError(f"more than one narrative for skill '{n.skill_id}'")
            seen.add(n.skill_id)
        return self


class Evidence(BaseModel):
    """A verbatim span of the narrative: text == narrative[start:end]."""

    start: int
    end: int
    text: str


class SkillAssessment(BaseModel):
    skill_id: str
    status: AssessmentStatus
    level: Level | None = None
    # Calibrated probability of `level`.
    confidence: float | None = None
    # Calibrated distribution over all four levels. Stage 2 needs the whole
    # distribution, not just the top class, to test how fragile a title is.
    probabilities: dict[Level, float] | None = None
    # Probability that the narrative contains enough evidence to rate at all.
    sufficiency: float | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    model_version: str | None = None
    rubric_version: str | None = None

    @model_validator(mode="after")
    def _level_matches_status(self) -> "SkillAssessment":
        if (self.status is AssessmentStatus.ASSESSED) != (self.level is not None):
            raise ValueError("level must be set exactly when status is 'assessed'")
        return self


class SkillProfile(BaseModel):
    person_id: str
    assessments: list[SkillAssessment]
    # Skills in the taxonomy with no narrative submitted.
    missing_skills: list[str] = Field(default_factory=list)
    taxonomy_version: str
    schema_version: str = SCHEMA_VERSION

    def get(self, skill_id: str) -> SkillAssessment | None:
        for a in self.assessments:
            if a.skill_id == skill_id:
                return a
        return None

    def levels(self) -> dict[str, Level]:
        """The assessed skills only, as skill -> level."""
        return {a.skill_id: a.level for a in self.assessments if a.level is not None}


class DecisionStatus(str, Enum):
    ASSIGNED = "assigned"
    # The discipline applies to this person, but a core skill is missing or
    # could not be rated, so no title is assigned.
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class TitleDecision(BaseModel):
    discipline: str
    status: DecisionStatus
    title: str | None = None
    # Id of the ladder rung that was matched, e.g. "ENG-3".
    matched_rule: str | None = None
    next_title: str | None = None
    # Human-readable reasons the next rung was not reached.
    unmet_for_next: list[str] = Field(default_factory=list)
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    # Other titles this person would get if one uncertain skill rating were
    # replaced by a plausible alternative.
    alternative_titles: list[str] = Field(default_factory=list)


class AssessmentResult(BaseModel):
    assessment_id: str
    person_id: str
    profile: SkillProfile
    decisions: list[TitleDecision]
    needs_review: bool
    rule_version: str
    schema_version: str = SCHEMA_VERSION
