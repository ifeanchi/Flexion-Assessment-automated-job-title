"""End-to-end assessment: narratives -> skill profile -> title decisions."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .calibration import TemperatureCalibrator
from .classifiers.base import Item, SkillClassifier, load_classifier
from .evidence import extract_evidence
from .schemas import (
    LEVELS,
    AssessmentRequest,
    AssessmentResult,
    AssessmentStatus,
    SkillAssessment,
    SkillProfile,
)
from .sensitivity import ReviewPolicy, apply_review_gate
from .taxonomy import Taxonomy, load_taxonomy
from .title_engine import Ladders, decide, load_ladders


class UnknownSkillError(ValueError):
    pass


@dataclass
class Assessor:
    classifier: SkillClassifier
    calibrator: TemperatureCalibrator = TemperatureCalibrator()
    taxonomy: Taxonomy = field(default_factory=load_taxonomy)
    ladders: Ladders | None = None
    policy: ReviewPolicy = ReviewPolicy()

    def __post_init__(self) -> None:
        if self.ladders is None:
            self.ladders = load_ladders(self.taxonomy)

    @classmethod
    def from_artifact(cls, directory: Path | str, **kwargs) -> "Assessor":
        classifier, calibrator, _ = load_classifier(directory)
        return cls(classifier=classifier, calibrator=calibrator, **kwargs)

    def assess_skills(self, items: Sequence[Item], with_evidence: bool = True) -> list[SkillAssessment]:
        """Stage 1. All of a person's narratives go to the model as one batch."""
        for skill_id, _ in items:
            if skill_id not in self.taxonomy.skills:
                raise UnknownSkillError(f"unknown skill '{skill_id}'")
        raw, sufficiency = self.classifier.predict(items)
        return self.to_assessments(items, raw, sufficiency, with_evidence)

    def to_assessments(
        self, items: Sequence[Item], raw: np.ndarray, sufficiency: np.ndarray, with_evidence: bool = True
    ) -> list[SkillAssessment]:
        """Turn raw model output into calibrated, contract-shaped assessments."""
        probabilities = self.calibrator(raw) if len(items) else raw
        ranks = [
            int(np.argmax(p)) if s >= 0.5 else None for p, s in zip(probabilities, sufficiency)
        ]
        if not with_evidence:
            evidence = [[] for _ in items]
        elif hasattr(self.classifier, "quoted_evidence"):
            # A model that quotes its own evidence (the LLM); unrated items get none.
            quoted = self.classifier.quoted_evidence(items)
            evidence = [spans if rank is not None else [] for spans, rank in zip(quoted, ranks)]
        else:
            evidence = extract_evidence(self.classifier, items, ranks, raw, sufficiency)
        out = []
        for (skill_id, _), p, s, rank, spans in zip(items, probabilities, sufficiency, ranks, evidence):
            rated = rank is not None
            out.append(
                SkillAssessment(
                    skill_id=skill_id,
                    status=AssessmentStatus.ASSESSED if rated else AssessmentStatus.INSUFFICIENT_EVIDENCE,
                    level=LEVELS[rank] if rated else None,
                    confidence=float(p[rank]) if rated else None,
                    probabilities={lv: float(p[lv.rank]) for lv in LEVELS},
                    sufficiency=float(s),
                    evidence=spans,
                    model_version=self.classifier.version,
                    rubric_version=self.taxonomy.version,
                )
            )
        return out

    def build_profile(self, person_id: str, assessments: list[SkillAssessment]) -> SkillProfile:
        submitted = {a.skill_id for a in assessments}
        return SkillProfile(
            person_id=person_id,
            assessments=assessments,
            missing_skills=[s for s in self.taxonomy.skills if s not in submitted],
            taxonomy_version=self.taxonomy.version,
        )

    def decide(self, profile: SkillProfile) -> AssessmentResult:
        """Stage 2. Takes a profile from any source, so stored profiles can be
        replayed against new rules, and rules can be tested with hand-made
        profiles and no model."""
        decisions = apply_review_gate(profile, decide(profile, self.ladders), self.ladders, self.policy)
        return AssessmentResult(
            assessment_id=str(uuid.uuid4()),
            person_id=profile.person_id,
            profile=profile,
            decisions=decisions,
            needs_review=any(d.needs_review for d in decisions),
            rule_version=self.ladders.version,
        )

    def assess(self, request: AssessmentRequest, with_evidence: bool = True) -> AssessmentResult:
        items = [(n.skill_id, n.text) for n in request.narratives]
        assessments = self.assess_skills(items, with_evidence=with_evidence)
        return self.decide(self.build_profile(request.person_id, assessments))
