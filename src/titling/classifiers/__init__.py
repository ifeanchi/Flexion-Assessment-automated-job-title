"""Stage 1 classifiers. All implement `SkillClassifier` and are interchangeable."""

from .base import SkillClassifier, load_classifier

__all__ = ["SkillClassifier", "load_classifier"]
