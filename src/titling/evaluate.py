"""Offline evaluation of a classifier, at skill level and at title level.

Title-level numbers are the ones that matter to the people being assessed.
"True" titles are what the rule engine gives for the true skill levels, so every
title error here is caused by stage 1. The rules are tested separately, with
hand-made profiles, in the unit tests.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .data.synthetic import LEVEL_NAMES, Sample
from .metrics import confusion, expected_calibration_error, level_metrics, sufficiency_metrics
from .pipeline import Assessor
from .schemas import LEVELS, AssessmentStatus, SkillAssessment
from .title_engine import decide

SWEEP = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def true_assessment(sample: Sample) -> SkillAssessment:
    if sample.level is None:
        return SkillAssessment(skill_id=sample.skill_id, status=AssessmentStatus.INSUFFICIENT_EVIDENCE)
    return SkillAssessment(
        skill_id=sample.skill_id, status=AssessmentStatus.ASSESSED, level=LEVELS[LEVEL_NAMES.index(sample.level)]
    )


def evaluate(assessor: Assessor, samples: list[Sample]) -> dict:
    items = [(s.skill_id, s.text) for s in samples]
    raw, sufficiency = assessor.classifier.predict(items)
    calibrated = assessor.calibrator(raw)

    rated = np.array([s.sufficient for s in samples])
    y = np.array([LEVEL_NAMES.index(s.level) for s in samples if s.sufficient])
    report: dict = level_metrics(y, calibrated[rated])
    report["ece_uncalibrated"] = expected_calibration_error(y, raw[rated])
    report.update(sufficiency_metrics(rated, sufficiency))
    report["confusion"] = confusion(y, calibrated[rated].argmax(axis=1))

    # Do people who write differently get rated differently for the same
    # evidence? Positive means rated higher than their true level on average.
    predicted = calibrated[rated].argmax(axis=1)
    styles = np.array([s.style for s in samples if s.sufficient])
    report["mean_signed_error_by_style"] = {
        style: float((predicted[styles == style] - y[styles == style]).mean())
        for style in sorted(set(styles))
    }

    # Reuse the predictions above: a second model call would double the cost
    # of evaluating an LLM.
    assessments = assessor.to_assessments(items, raw, sufficiency, with_evidence=False)
    by_person: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_person[s.person_id].append(i)

    profiles = []
    for person_id, rows in by_person.items():
        predicted_profile = assessor.build_profile(person_id, [assessments[i] for i in rows])
        true_profile = assessor.build_profile(person_id, [true_assessment(samples[i]) for i in rows])
        truth = {d.discipline: d.title for d in decide(true_profile, assessor.ladders)}
        profiles.append((predicted_profile, truth))

    report["title"] = _title_metrics(assessor, profiles)
    report["coverage_curve"] = [
        {"alternative_level": t, **_title_metrics(replace(assessor, policy=replace(assessor.policy, alternative_level=t)), profiles)}
        for t in SWEEP
    ]
    return report


def _title_metrics(assessor: Assessor, profiles: list) -> dict[str, float]:
    correct, reviewed = [], []
    for predicted_profile, truth in profiles:
        for decision in assessor.decide(predicted_profile).decisions:
            correct.append(decision.title == truth[decision.discipline])
            reviewed.append(decision.needs_review)
    correct_arr, reviewed_arr = np.array(correct), np.array(reviewed)
    auto = ~reviewed_arr
    return {
        "decisions": int(len(correct_arr)),
        # Before any human looks at anything.
        "title_accuracy": float(correct_arr.mean()),
        # Share of decisions assigned without review.
        "automation_coverage": float(auto.mean()),
        # The headline number: how often an unreviewed title is right.
        "auto_title_accuracy": float(correct_arr[auto].mean()) if auto.any() else float("nan"),
        # Should be clearly lower: the gate is meant to catch the errors.
        "reviewed_title_accuracy": float(correct_arr[reviewed_arr].mean()) if reviewed_arr.any() else float("nan"),
        # Of the titles the model got wrong, the share the gate sent to a person.
        "errors_caught": float(reviewed_arr[~correct_arr].mean()) if (~correct_arr).any() else float("nan"),
    }


def flatten(report: dict) -> dict[str, float]:
    """Scalar metrics only, for an experiment tracker."""
    flat = {k: v for k, v in report.items() if isinstance(v, (int, float))}
    flat.update(report["title"])
    flat.update({f"signed_error_{k}": v for k, v in report["mean_signed_error_by_style"].items()})
    return flat
