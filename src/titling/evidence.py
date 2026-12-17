"""Evidence spans by occlusion.

A classification head outputs scores, not a quote, and attention weights are not
a faithful explanation. So the evidence shown to a reviewer is found by asking
the model directly: remove one sentence, re-score, and see how much support for
the rating drops. The sentences whose removal hurts most are the evidence.

This works with any classifier, costs one extra batched call, and every span is
verbatim by construction.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .classifiers.base import Item, SkillClassifier
from .schemas import Evidence

_SENTENCE = re.compile(r"[^.!?\n]+[.!?]*")


def split_sentences(text: str) -> list[Evidence]:
    spans = []
    for match in _SENTENCE.finditer(text):
        raw = match.group()
        stripped = raw.strip()
        if not stripped:
            continue
        start = match.start() + (len(raw) - len(raw.lstrip()))
        spans.append(Evidence(start=start, end=start + len(stripped), text=stripped))
    return spans


def verify_spans(text: str, spans: Sequence[Evidence]) -> bool:
    """True when every span is an exact quote. Use this on any evidence that did
    not come from this module, such as quotes returned by an LLM."""
    return all(0 <= s.start <= s.end <= len(text) and text[s.start:s.end] == s.text for s in spans)


def _support(probabilities: np.ndarray, sufficiency: np.ndarray, rank: int) -> np.ndarray:
    # Support for "rateable, and at least this level".
    return sufficiency * probabilities[:, rank:].sum(axis=1)


def extract_evidence(
    classifier: SkillClassifier,
    items: Sequence[Item],
    ranks: Sequence[int | None],
    base_probabilities: np.ndarray,
    base_sufficiency: np.ndarray,
    min_drop: float = 0.02,
) -> list[list[Evidence]]:
    """For each rated item, the sentences that most support its rating.

    Items with rank None (unrated) get no evidence.
    """
    sentences = [split_sentences(text) if rank is not None else [] for (_, text), rank in zip(items, ranks)]
    variants: list[Item] = []
    owners: list[tuple[int, int]] = []
    for i, (skill_id, text) in enumerate(items):
        if len(sentences[i]) < 2:
            continue
        for j, span in enumerate(sentences[i]):
            variants.append((skill_id, (text[: span.start] + text[span.end:]).strip()))
            owners.append((i, j))

    drops: dict[int, dict[int, float]] = {}
    if variants:
        probabilities, sufficiency = classifier.predict(variants)
        for k, (i, j) in enumerate(owners):
            rank = ranks[i]
            before = _support(base_probabilities[i : i + 1], base_sufficiency[i : i + 1], rank)[0]
            after = _support(probabilities[k : k + 1], sufficiency[k : k + 1], rank)[0]
            drops.setdefault(i, {})[j] = float(before - after)

    out: list[list[Evidence]] = []
    for i, spans in enumerate(sentences):
        if not spans:
            out.append([])
        elif len(spans) == 1:
            out.append(spans)
        else:
            scored = drops[i]
            top = max(scored.values())
            if top < min_drop:
                # No single sentence carries the rating; show the strongest one.
                out.append([spans[max(scored, key=scored.get)]])
            else:
                out.append([spans[j] for j in sorted(scored) if scored[j] >= max(min_drop, 0.5 * top)])
    return out
