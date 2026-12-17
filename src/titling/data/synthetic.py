"""Synthetic micro-narratives with known labels.

There is no real labelled data for this problem, so the prototype generates its
own. Read every metric produced from it as a check that the pipeline works, not
as an estimate of real-world accuracy: these narratives are far more regular
than what people write.

Three things keep the task from being trivial:

* Mixed evidence. About one evidence sentence in seven comes from an adjacent
  level, as real narratives mix junior and senior work. The label stays the
  person's true level, so the best achievable accuracy is below 100%.
* Unseen phrasing. Training draws on four sentences per pool; validation and
  test draw on all six. Validation has to look like test, not like train,
  because the calibrator is fitted on it: a calibrator fitted on text the model
  has memorised learns that the model is more reliable than it is.
* Unrateable narratives. About one in ten names the skill and says nothing
  that could be rated.

The split is by person, never by narrative, so one author's writing cannot be
on both sides.

    python -m titling.data.synthetic --out data
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..schemas import LEVELS
from ..taxonomy import Taxonomy, load_taxonomy
from ..title_engine import Ladders, load_ladders
from .fragments import ACTIVITIES, FILLER, FLUFF, GENERIC, VAGUE

LEVEL_NAMES = [lv.value for lv in LEVELS]
TRAIN_POOL = 4  # sentences per pool visible to training
STYLES = ["plain", "terse", "polished"]


@dataclass
class Sample:
    person_id: str
    skill_id: str
    text: str
    level: str | None  # None when the narrative is unrateable
    sufficient: bool
    style: str
    split: str


def terse(sentence: str) -> str:
    """Drop the leading pronoun, as in note-style writing: 'Led the migration...'."""
    for prefix in ("I am ", "I have ", "I "):
        if sentence.startswith(prefix):
            rest = sentence[len(prefix):]
            return rest[0].upper() + rest[1:]
    return sentence


def polished(sentences: list[str], rng: np.random.Generator) -> list[str]:
    """Wrap the same evidence in flattering, empty sentences."""
    fluff = list(rng.choice(FLUFF, size=2, replace=False))
    return [fluff[0], *sentences, fluff[1]]


def compose(
    skill_id: str,
    level: str,
    rng: np.random.Generator,
    pool: int,
    style: str = "plain",
    mix_rate: float = 0.15,
) -> str:
    rank = LEVEL_NAMES.index(level)
    count = int(rng.choice([1, 2, 3], p=[0.2, 0.5, 0.3]))
    chosen: list[str] = []
    mixed = False
    for _ in range(count):
        source = rank
        if count > 1 and not mixed and rng.random() < mix_rate:
            options = [r for r in (rank - 1, rank + 1) if 0 <= r < len(LEVEL_NAMES)]
            source = int(rng.choice(options))
            mixed = True
        candidates = [s for s in ACTIVITIES[skill_id][LEVEL_NAMES[source]][:pool] if s not in chosen]
        chosen.append(str(rng.choice(candidates)))
    if rng.random() < 0.5:
        chosen.append(str(rng.choice(GENERIC[level][:pool])))
    if rng.random() < 0.3:
        chosen.append(str(rng.choice(FILLER)))
    order = rng.permutation(len(chosen))
    sentences = [chosen[i] for i in order]
    return render(sentences, style, rng)


def compose_vague(skill_name: str, rng: np.random.Generator, style: str = "plain") -> str:
    count = int(rng.choice([1, 2], p=[0.6, 0.4]))
    templates = rng.choice(VAGUE, size=count, replace=False)
    lowered = skill_name.lower()
    sentences = [
        str(t).format(skill=lowered, skill_cap=lowered[0].upper() + lowered[1:]) for t in templates
    ]
    if rng.random() < 0.3:
        sentences.append(str(rng.choice(FILLER)))
    return render(sentences, style, rng)


def render(sentences: list[str], style: str, rng: np.random.Generator) -> str:
    if style == "terse":
        sentences = [terse(s) for s in sentences]
    elif style == "polished":
        sentences = polished(sentences, rng)
    return " ".join(sentences)


def _person(
    pid: str, split: str, rng: np.random.Generator, taxonomy: Taxonomy, ladders: Ladders
) -> list[Sample]:
    pool = TRAIN_POOL if split == "train" else 6
    disciplines = list(ladders.disciplines.values())
    picked = rng.choice(len(disciplines), size=1 if rng.random() < 0.75 else 2, replace=False)
    skills: dict[str, bool] = {}  # skill -> is a required skill
    for i in picked:
        d = disciplines[int(i)]
        for s in d.skills:
            skills[s] = skills.get(s, False) or s in d.required_skills

    seniority = float(rng.choice([0, 1, 2, 3], p=[0.25, 0.33, 0.27, 0.15]))
    samples = []
    for skill_id, required in skills.items():
        if rng.random() > (0.95 if required else 0.8):
            continue  # no narrative submitted for this skill
        style = str(rng.choice(STYLES, p=[0.7, 0.15, 0.15]))
        if rng.random() < 0.1:
            text = compose_vague(taxonomy.skills[skill_id].name, rng, style)
            samples.append(Sample(pid, skill_id, text, None, False, style, split))
            continue
        rank = int(np.clip(round(seniority + rng.normal(0, 0.6)), 0, 3))
        level = LEVEL_NAMES[rank]
        text = compose(skill_id, level, rng, pool, style)
        samples.append(Sample(pid, skill_id, text, level, True, style, split))
    return samples


def generate(seed: int = 7, train: int = 900, val: int = 200, test: int = 300) -> list[Sample]:
    rng = np.random.default_rng(seed)
    taxonomy = load_taxonomy()
    ladders = load_ladders(taxonomy)
    samples: list[Sample] = []
    for split, count in (("train", train), ("val", val), ("test", test)):
        for i in range(count):
            samples.extend(_person(f"{split}-{i:04d}", split, rng, taxonomy, ladders))
    return samples


def write(samples: list[Sample], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for s in samples:
                if s.split == split:
                    f.write(json.dumps(asdict(s)) + "\n")


def load(split: str, data_dir: Path = Path("data")) -> list[Sample]:
    path = data_dir / f"{split}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [Sample(**json.loads(line)) for line in f]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    samples = generate(seed=args.seed)
    write(samples, args.out)
    for split in ("train", "val", "test"):
        part = [s for s in samples if s.split == split]
        people = len({s.person_id for s in part})
        by_level = {lv: sum(1 for s in part if s.level == lv) for lv in LEVEL_NAMES}
        unrated = sum(1 for s in part if not s.sufficient)
        print(f"{split:5s} {people:4d} people {len(part):5d} narratives {by_level} unrateable={unrated}")


if __name__ == "__main__":
    main()
