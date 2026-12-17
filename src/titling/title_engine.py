"""Stage 2: deterministic title assignment.

2A  Discipline eligibility: does this person have enough rated core skills for
    the discipline to be judged at all?
2B  Ladder evaluation: the highest rung whose thresholds are all met.

Everything here is a pure function of (skill levels, ladder config). No model,
no randomness, no I/O after loading the config.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Mapping

import yaml

from .schemas import (
    LEVELS,
    AssessmentStatus,
    DecisionStatus,
    Level,
    SkillProfile,
    TitleDecision,
)
from .taxonomy import CONFIG_DIR, Taxonomy

Levels = Mapping[str, Level]
Thresholds = dict[str, Level]


def _met(thresholds: Thresholds, levels: Levels) -> bool:
    return all(s in levels and levels[s].rank >= need.rank for s, need in thresholds.items())


def _describe_gap(thresholds: Thresholds, levels: Levels) -> list[str]:
    gaps = []
    for skill, need in thresholds.items():
        have = levels.get(skill)
        if have is None:
            gaps.append(f"{skill}: needs {need.value}, not rated")
        elif have.rank < need.rank:
            gaps.append(f"{skill}: needs {need.value}, rated {have.value}")
    return gaps


@dataclass(frozen=True)
class Rung:
    id: str
    name: str
    all_of: Thresholds = field(default_factory=dict)
    any_of: tuple[Thresholds, ...] = ()

    def satisfied(self, levels: Levels) -> bool:
        if not _met(self.all_of, levels):
            return False
        return not self.any_of or any(_met(alt, levels) for alt in self.any_of)

    def unmet(self, levels: Levels) -> list[str]:
        gaps = _describe_gap(self.all_of, levels)
        if self.any_of and not any(_met(alt, levels) for alt in self.any_of):
            options = [", ".join(_describe_gap(alt, levels)) for alt in self.any_of]
            gaps.append("one of: " + " | ".join(f"({o})" for o in options))
        return gaps

    def skills(self) -> set[str]:
        out = set(self.all_of)
        for alt in self.any_of:
            out |= set(alt)
        return out


@dataclass(frozen=True)
class Discipline:
    id: str
    name: str
    required_skills: tuple[str, ...]
    minimum_assessed: int
    skills: tuple[str, ...]
    rungs: tuple[Rung, ...]

    def eligible(self, levels: Levels) -> bool:
        if any(s not in levels for s in self.required_skills):
            return False
        return sum(1 for s in self.skills if s in levels) >= self.minimum_assessed

    def title_for(self, levels: Levels) -> Rung | None:
        """The highest satisfied rung, or None when the person is not eligible."""
        if not self.eligible(levels):
            return None
        best = None
        for rung in self.rungs:
            if rung.satisfied(levels):
                best = rung
        return best


@dataclass(frozen=True)
class Ladders:
    version: str
    disciplines: dict[str, Discipline]


def _thresholds(raw: dict | None) -> Thresholds:
    return {skill: Level(level) for skill, level in (raw or {}).items()}


def load_ladders(taxonomy: Taxonomy, path: Path | None = None) -> Ladders:
    raw = yaml.safe_load((path or CONFIG_DIR / "ladders.yaml").read_text(encoding="utf-8"))
    disciplines = {}
    for did, body in raw["disciplines"].items():
        rungs = tuple(
            Rung(
                id=t["id"],
                name=t["name"],
                all_of=_thresholds(t.get("all_of")),
                any_of=tuple(_thresholds(alt) for alt in t.get("any_of", [])),
            )
            for t in body["titles"]
        )
        disciplines[did] = Discipline(
            id=did,
            name=body["name"],
            required_skills=tuple(body["eligibility"]["required_skills"]),
            minimum_assessed=int(body["eligibility"]["minimum_assessed"]),
            skills=tuple(body["skills"]),
            rungs=rungs,
        )
    ladders = Ladders(version=str(raw["version"]), disciplines=disciplines)
    problems = validate_ladders(ladders, taxonomy)
    if problems:
        raise ValueError("invalid ladder config:\n  " + "\n  ".join(problems))
    return ladders


def validate_ladders(ladders: Ladders, taxonomy: Taxonomy) -> list[str]:
    """Lint the ladder config. Returns a list of problems, empty when valid.

    The nesting check is exhaustive: every combination of {unrated, novice,
    competent, expert, master} over the discipline's skills. That is at most
    5^6 profiles per discipline here, so brute force is fine and leaves no
    cases to reason about.
    """
    problems: list[str] = []
    for d in ladders.disciplines.values():
        known = set(d.skills)
        before = len(problems)
        for s in d.skills:
            if s not in taxonomy.skills:
                problems.append(f"{d.id}: skill '{s}' is not in the taxonomy")
        for s in d.required_skills:
            if s not in known:
                problems.append(f"{d.id}: required skill '{s}' is not in the discipline's skills")
        for rung in d.rungs:
            for s in rung.skills() - known:
                problems.append(f"{d.id}/{rung.id}: uses skill '{s}' outside the discipline")
        if len({r.id for r in d.rungs}) != len(d.rungs):
            problems.append(f"{d.id}: duplicate rung ids")
        if len(problems) > before:
            continue  # the checks below assume the references above are sound

        # Any eligible person must get at least the bottom title.
        floor = {s: Level.NOVICE for s in d.required_skills}
        if not d.rungs[0].satisfied(floor):
            problems.append(
                f"{d.id}/{d.rungs[0].id}: bottom rung is not met by novice ratings in the required skills"
            )

        # Nesting: satisfying a rung implies satisfying every rung below it.
        states: list[Level | None] = [None, *LEVELS]
        for combo in product(states, repeat=len(d.skills)):
            levels = {s: lv for s, lv in zip(d.skills, combo) if lv is not None}
            for lower, upper in zip(d.rungs, d.rungs[1:]):
                if upper.satisfied(levels) and not lower.satisfied(levels):
                    shown = {s: lv.value for s, lv in levels.items()}
                    problems.append(
                        f"{d.id}: {upper.id} can be met without {lower.id}, e.g. {shown}"
                    )
                    break
            else:
                continue
            break
    return problems


def decide(profile: SkillProfile, ladders: Ladders) -> list[TitleDecision]:
    """One decision per discipline that applies to the person.

    A discipline applies when the person submitted a narrative for at least one
    of its required skills. Disciplines that do not apply are left out, so a
    designer is not told they lack evidence for an engineering title.
    """
    levels = profile.levels()
    submitted = {a.skill_id for a in profile.assessments}
    decisions = []
    for d in ladders.disciplines.values():
        if not any(s in submitted for s in d.required_skills):
            continue
        decisions.append(_decide_one(d, levels, profile))
    return decisions


def _decide_one(d: Discipline, levels: Levels, profile: SkillProfile) -> TitleDecision:
    rung = d.title_for(levels)
    if rung is None:
        reasons = []
        for s in d.required_skills:
            a = profile.get(s)
            if a is None:
                reasons.append(f"{s}: no narrative submitted")
            elif a.status is AssessmentStatus.INSUFFICIENT_EVIDENCE:
                reasons.append(f"{s}: narrative does not contain enough evidence to rate")
        rated = sum(1 for s in d.skills if s in levels)
        if rated < d.minimum_assessed:
            reasons.append(f"only {rated} of the required {d.minimum_assessed} skills are rated")
        return TitleDecision(
            discipline=d.id,
            status=DecisionStatus.INSUFFICIENT_EVIDENCE,
            needs_review=True,
            review_reasons=reasons,
        )

    index = d.rungs.index(rung)
    nxt = d.rungs[index + 1] if index + 1 < len(d.rungs) else None
    return TitleDecision(
        discipline=d.id,
        status=DecisionStatus.ASSIGNED,
        title=rung.name,
        matched_rule=rung.id,
        next_title=nxt.name if nxt else None,
        unmet_for_next=nxt.unmet(levels) if nxt else [],
    )
