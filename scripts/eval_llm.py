"""Evaluate the rubric-prompted LLM on the same held-out set as the trained models.

    ant auth login            # or set ANTHROPIC_API_KEY
    pip install anthropic
    python scripts/eval_llm.py --people 40 --few-shot

This calls a paid API, about one request per 40 narratives (a person writes
about five here). Start with a small --people. Few-shot examples are drawn from
the training split only, never from the people being evaluated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from titling.classifiers.llm import LLMClassifier
from titling.data.synthetic import load
from titling.evaluate import evaluate
from titling.exemplars import Exemplar, ExemplarIndex
from titling.pipeline import Assessor
from titling.taxonomy import load_taxonomy
from titling.train import fit_calibrator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--people", type=int, default=40, help="test people to rate")
    parser.add_argument("--calibration-people", type=int, default=20)
    parser.add_argument("--few-shot", action="store_true", help="retrieve rated examples from the training split")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    taxonomy = load_taxonomy()
    exemplars = None
    if args.few_shot:
        exemplars = ExemplarIndex(
            [Exemplar(s.skill_id, s.text, s.level, taxonomy.version) for s in load("train", args.data)]
        )
    classifier = LLMClassifier(model=args.model, effort=args.effort, taxonomy=taxonomy, exemplars=exemplars)

    def first_people(split: str, count: int):
        rows = load(split, args.data)
        keep = set(sorted({s.person_id for s in rows})[:count])
        return [s for s in rows if s.person_id in keep]

    calibrator = fit_calibrator(classifier, first_people("val", args.calibration_people))
    report = evaluate(Assessor(classifier=classifier, calibrator=calibrator), first_people("test", args.people))
    report["temperature"] = calibrator.temperature
    report.pop("coverage_curve")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
