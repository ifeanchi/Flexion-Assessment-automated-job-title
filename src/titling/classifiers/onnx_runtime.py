"""Serves an exported encoder with ONNX Runtime.

No PyTorch at inference time: the serving image needs onnxruntime, the tokenizer
and numpy. Runs on CPU by default, which is what makes the INT8-quantized model
worth having.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from ..taxonomy import Taxonomy, load_taxonomy
from .base import Item


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def level_probabilities(level_logits: np.ndarray, head: str) -> np.ndarray:
    """Same arithmetic as the PyTorch model's, in numpy."""
    if head != "coral":
        shifted = np.exp(level_logits - level_logits.max(axis=1, keepdims=True))
        return shifted / shifted.sum(axis=1, keepdims=True)
    exceed = _sigmoid(level_logits)
    ones, zeros = np.ones_like(exceed[:, :1]), np.zeros_like(exceed[:, :1])
    p = np.clip(np.hstack([ones, exceed]) - np.hstack([exceed, zeros]), 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


class OnnxClassifier:
    def __init__(
        self,
        session: ort.InferenceSession,
        tokenizer,
        head: str,
        max_length: int,
        version: str,
        taxonomy: Taxonomy | None = None,
    ):
        self.session = session
        self.tokenizer = tokenizer
        self.head = head
        self.max_length = max_length
        self.version = version
        self.taxonomy = taxonomy or load_taxonomy()

    def predict(self, items: Sequence[Item], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        if not items:
            return np.zeros((0, 4)), np.zeros(0)
        order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
        probabilities = np.zeros((len(items), 4))
        sufficiency = np.zeros(len(items))
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = self.tokenizer(
                [self.taxonomy.prompt(items[i][0]) for i in rows],
                [items[i][1] for i in rows],
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_tensors="np",
            )
            level_logits, sufficiency_logit = self.session.run(
                None,
                {
                    "input_ids": batch["input_ids"].astype(np.int64),
                    "attention_mask": batch["attention_mask"].astype(np.int64),
                },
            )
            probabilities[rows] = level_probabilities(level_logits.astype(np.float64), self.head)
            sufficiency[rows] = _sigmoid(sufficiency_logit.astype(np.float64))
        return probabilities, sufficiency

    @classmethod
    def load(cls, directory: Path) -> "OnnxClassifier":
        blob = json.loads((directory / "encoder.json").read_text(encoding="utf-8"))
        session = ort.InferenceSession(str(directory / "model.onnx"), providers=["CPUExecutionProvider"])
        return cls(
            session,
            AutoTokenizer.from_pretrained(directory),
            head=blob["config"]["head"],
            max_length=blob["config"]["max_length"],
            version=blob["version"],
        )
