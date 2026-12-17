"""The interface every stage 1 model implements, and artifact loading.

A model artifact is a directory with a `meta.json` describing what is inside.
Serving reads only that directory, so a model can be trained on one machine,
registered, and promoted without the serving code knowing how it was built.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from ..calibration import TemperatureCalibrator

# (skill_id, narrative text)
Item = tuple[str, str]


class SkillClassifier(Protocol):
    version: str

    def predict(self, items: Sequence[Item]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (level probabilities of shape (n, 4), sufficiency of shape (n,)).

        Level probabilities are uncalibrated and are produced for every item,
        including ones the model thinks are unrateable. The caller decides what
        to do with them.
        """
        ...


def write_meta(directory: Path, **meta) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def read_meta(directory: Path) -> dict:
    return json.loads((directory / "meta.json").read_text(encoding="utf-8"))


def load_classifier(directory: Path | str) -> tuple[SkillClassifier, TemperatureCalibrator, dict]:
    directory = Path(directory)
    meta = read_meta(directory)
    if meta["kind"] == "tfidf":
        from .tfidf import TfidfClassifier

        model: SkillClassifier = TfidfClassifier.load(directory)
    elif meta["kind"] == "encoder":
        from .encoder import EncoderClassifier

        model = EncoderClassifier.load(directory)
    elif meta["kind"] == "onnx":
        from .onnx_runtime import OnnxClassifier

        model = OnnxClassifier.load(directory)
    elif meta["kind"] == "ensemble":
        from .ensemble import EnsembleClassifier

        model = EnsembleClassifier.load(directory)
    else:
        raise ValueError(f"unknown model kind '{meta['kind']}' in {directory}")
    return model, TemperatureCalibrator(float(meta.get("temperature", 1.0))), meta
