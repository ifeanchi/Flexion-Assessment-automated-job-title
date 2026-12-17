from __future__ import annotations

import os

import pytest

from titling.calibration import TemperatureCalibrator
from titling.classifiers.tfidf import TfidfClassifier
from titling.data.synthetic import LEVEL_NAMES, generate
from titling.pipeline import Assessor
from titling.schemas import LEVELS, AssessmentStatus, Level, SkillAssessment, SkillProfile
from titling.taxonomy import load_taxonomy
from titling.title_engine import load_ladders
from titling.train import fit_calibrator, items, ranks


@pytest.fixture(scope="session")
def taxonomy():
    return load_taxonomy()


@pytest.fixture(scope="session")
def ladders(taxonomy):
    return load_ladders(taxonomy)


def make_profile(
    levels: dict[str, str],
    unrateable: tuple[str, ...] = (),
    probabilities: dict[str, dict[str, float]] | None = None,
    sufficiency: dict[str, float] | None = None,
) -> SkillProfile:
    """A hand-made skill profile, so the rules can be tested with no model.

    Skills without an entry in `probabilities` are treated as certain.
    """
    probabilities = probabilities or {}
    sufficiency = sufficiency or {}
    assessments = []
    for skill_id, level in levels.items():
        p = probabilities.get(skill_id, {level: 1.0})
        assessments.append(
            SkillAssessment(
                skill_id=skill_id,
                status=AssessmentStatus.ASSESSED,
                level=Level(level),
                confidence=p.get(level, 0.0),
                probabilities={lv: p.get(lv.value, 0.0) for lv in LEVELS},
                sufficiency=sufficiency.get(skill_id, 1.0),
            )
        )
    for skill_id in unrateable:
        assessments.append(
            SkillAssessment(
                skill_id=skill_id,
                status=AssessmentStatus.INSUFFICIENT_EVIDENCE,
                probabilities={lv: 0.25 for lv in LEVELS},
                sufficiency=sufficiency.get(skill_id, 0.0),
            )
        )
    return SkillProfile(person_id="p-1", assessments=assessments, taxonomy_version="test")


@pytest.fixture(scope="session")
def dataset():
    """A fresh synthetic dataset, so the tests do not depend on files on disk."""
    samples = generate(seed=11, train=500, val=120, test=200)
    return {split: [s for s in samples if s.split == split] for split in ("train", "val", "test")}


@pytest.fixture(scope="session")
def baseline(dataset) -> Assessor:
    """The pipeline with a baseline model trained in a couple of seconds."""
    classifier = TfidfClassifier.train(items(dataset["train"]), ranks(dataset["train"]), version="tfidf-test")
    calibrator: TemperatureCalibrator = fit_calibrator(classifier, dataset["val"])
    return Assessor(classifier=classifier, calibrator=calibrator)


@pytest.fixture(scope="session")
def assessor(baseline) -> Assessor:
    """The model under test: a trained artifact if TEST_MODEL_DIR is set,
    otherwise the in-session baseline."""
    directory = os.environ.get("TEST_MODEL_DIR")
    return Assessor.from_artifact(directory) if directory else baseline


def rank_of(level: str) -> int:
    return LEVEL_NAMES.index(level)
