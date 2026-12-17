"""Loads the versioned skill taxonomy and rubrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .schemas import LEVELS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    rubric: str


@dataclass(frozen=True)
class Taxonomy:
    version: str
    skills: dict[str, Skill]
    level_definitions: dict[str, str]

    def prompt(self, skill_id: str) -> str:
        """The text a classifier reads alongside the narrative."""
        s = self.skills[skill_id]
        return f"{s.name}: {s.rubric}"


def load_taxonomy(path: Path | None = None) -> Taxonomy:
    raw = yaml.safe_load((path or CONFIG_DIR / "taxonomy.yaml").read_text(encoding="utf-8"))
    if raw["levels"] != [lv.value for lv in LEVELS]:
        raise ValueError("taxonomy levels do not match the Level enum")
    skills = {
        sid: Skill(id=sid, name=body["name"], rubric=body["rubric"])
        for sid, body in raw["skills"].items()
    }
    return Taxonomy(
        version=str(raw["version"]),
        skills=skills,
        level_definitions=raw["level_definitions"],
    )
