"""Exemplar retrieval: the one place this system uses a vector index.

The fine-tuned encoder classifies a narrative directly and needs no retrieval.
An index earns its place in three other jobs:

* few-shot examples for the LLM classifier (below),
* showing a reviewer similar, already-verified narratives next to a hard case,
* finding near-duplicates before they leak between train and test.

This implementation is an in-memory stand-in with the same interface a pgvector
table would have: add rows with metadata, query by vector with a metadata
filter. The embedding here is TF-IDF, which is enough to exercise the interface;
production would use a sentence-embedding model.

Two rules matter more than the storage engine:

* Only expert-verified narratives go in. A model's own predictions are never
  exemplars.
* Nothing from an evaluation set goes in, or few-shot evaluation is measuring
  recall of the answer key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Exemplar:
    skill_id: str
    text: str
    level: str | None  # None for a verified "not enough evidence" example
    rubric_version: str


class ExemplarIndex:
    def __init__(self, exemplars: Sequence[Exemplar]):
        self.exemplars = list(exemplars)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        # Rows are L2-normalised, so a dot product is cosine similarity.
        self._matrix = self._vectorizer.fit_transform([e.text for e in self.exemplars])
        self._skills = np.array([e.skill_id for e in self.exemplars])

    def search(self, skill_id: str, text: str, k: int = 4, per_level: int = 1) -> list[Exemplar]:
        """The most similar exemplars for the same skill, at most `per_level`
        from each level so the examples span the scale instead of all agreeing."""
        rows = np.flatnonzero(self._skills == skill_id)
        if len(rows) == 0:
            return []
        scores = (self._matrix[rows] @ self._vectorizer.transform([text]).T).toarray().ravel()
        picked: list[Exemplar] = []
        taken: dict[str | None, int] = {}
        for i in np.argsort(-scores):
            exemplar = self.exemplars[rows[i]]
            if exemplar.text == text:
                continue  # never hand the model the narrative it is rating
            if taken.get(exemplar.level, 0) >= per_level:
                continue
            picked.append(exemplar)
            taken[exemplar.level] = taken.get(exemplar.level, 0) + 1
            if len(picked) == k:
                break
        return picked

    def near_duplicates(self, text: str, threshold: float = 0.9) -> list[Exemplar]:
        scores = (self._matrix @ self._vectorizer.transform([text]).T).toarray().ravel()
        return [self.exemplars[i] for i in np.flatnonzero(scores >= threshold)]
