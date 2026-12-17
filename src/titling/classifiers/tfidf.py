"""Baseline: TF-IDF features with logistic regression.

This is the bar every heavier model has to clear. It trains in seconds, runs on
a CPU in microseconds, and has no dependency on a GPU or a model download, so it
is also the fallback the service can run anywhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from .base import Item


def _text(item: Item) -> str:
    skill_id, narrative = item
    # The skill is a feature: the same words can mean different levels in
    # different skills.
    return f"skillid_{skill_id} {narrative}"


def _pipeline() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=2000),
    )


class TfidfClassifier:
    def __init__(self, level_model: Pipeline, sufficiency_model: Pipeline, version: str):
        self.level_model = level_model
        self.sufficiency_model = sufficiency_model
        self.version = version

    @classmethod
    def train(
        cls,
        items: Sequence[Item],
        level_ranks: Sequence[int | None],
        version: str,
    ) -> "TfidfClassifier":
        texts = [_text(i) for i in items]
        rated = [i for i, rank in enumerate(level_ranks) if rank is not None]
        level_model = _pipeline().fit([texts[i] for i in rated], [level_ranks[i] for i in rated])
        sufficiency_model = _pipeline().fit(texts, [rank is not None for rank in level_ranks])
        return cls(level_model, sufficiency_model, version)

    def predict(self, items: Sequence[Item]) -> tuple[np.ndarray, np.ndarray]:
        if not items:
            return np.zeros((0, 4)), np.zeros(0)
        texts = [_text(i) for i in items]
        return (
            self.level_model.predict_proba(texts),
            self.sufficiency_model.predict_proba(texts)[:, 1],
        )

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"level": self.level_model, "sufficiency": self.sufficiency_model, "version": self.version},
            directory / "model.joblib",
        )

    @classmethod
    def load(cls, directory: Path) -> "TfidfClassifier":
        blob = joblib.load(directory / "model.joblib")
        return cls(blob["level"], blob["sufficiency"], blob["version"])
