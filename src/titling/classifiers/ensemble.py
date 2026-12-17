"""Weighted average of several classifiers' calibrated probabilities.

Built for a specific, measured reason. The fine-tuned encoder rates more
accurately than the TF-IDF baseline, but when it is wrong it is usually
confident, so the review gate misses most of its errors. The baseline is the
opposite: less accurate, more honest about what it is unsure of. Their errors
also differ in kind. Averaging the two makes disagreement between them show up
as probability spread over two levels, which is exactly what the gate looks for.

The baseline costs microseconds per narrative, so the second opinion is free.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from ..calibration import TemperatureCalibrator
from .base import Item, SkillClassifier, load_classifier, read_meta


class EnsembleClassifier:
    def __init__(
        self,
        members: Sequence[tuple[SkillClassifier, TemperatureCalibrator]],
        weights: Sequence[float],
        version: str,
        sources: Sequence[Path] = (),
    ):
        if len(members) != len(weights) or not members:
            raise ValueError("need one weight per member")
        self.members = list(members)
        self.weights = np.array(weights, dtype=float) / float(np.sum(weights))
        self.version = version
        self.sources = [Path(s) for s in sources]

    @classmethod
    def from_artifacts(cls, directories: Sequence[Path], weights: Sequence[float], version: str):
        members = [load_classifier(d)[:2] for d in directories]
        return cls(members, weights, version, sources=directories)

    def predict(self, items: Sequence[Item]) -> tuple[np.ndarray, np.ndarray]:
        if not items:
            return np.zeros((0, 4)), np.zeros(0)
        probabilities, sufficiency = np.zeros((len(items), 4)), np.zeros(len(items))
        for (classifier, calibrator), weight in zip(self.members, self.weights):
            p, s = classifier.predict(items)
            # Each member is calibrated before averaging, so an overconfident
            # member does not drown out the others.
            probabilities += weight * calibrator(p)
            sufficiency += weight * s
        return probabilities, sufficiency

    def save(self, directory: Path) -> None:
        """Copies the members in, so the artifact is self-contained."""
        directory.mkdir(parents=True, exist_ok=True)
        names = []
        for i, source in enumerate(self.sources):
            name = f"member_{i}"
            shutil.copytree(source, directory / name, dirs_exist_ok=True)
            names.append({"dir": name, "version": read_meta(source)["version"]})
        (directory / "ensemble.json").write_text(
            json.dumps({"version": self.version, "weights": self.weights.tolist(), "members": names}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "EnsembleClassifier":
        blob = json.loads((directory / "ensemble.json").read_text(encoding="utf-8"))
        sources = [directory / m["dir"] for m in blob["members"]]
        return cls.from_artifacts(sources, blob["weights"], blob["version"])
