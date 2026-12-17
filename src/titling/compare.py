"""Re-evaluate every trained model on the same test set and print one table.

    python -m titling.compare

Numbers logged at training time are only comparable if every run saw the same
data and the same evaluation code. Re-scoring the saved artifacts side by side
removes that doubt.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .classifiers.base import read_meta
from .data.synthetic import load
from .evaluate import evaluate
from .pipeline import Assessor

COLUMNS = [
    ("QWK", "qwk", ".3f"),
    ("Accuracy", "accuracy", ".3f"),
    ("Severe errors", "severe_error_rate", ".1%"),
    ("ECE before", "ece_uncalibrated", ".3f"),
    ("ECE after", "ece", ".3f"),
    ("Unrateable F1", "unrateable_f1", ".3f"),
]
TITLE_COLUMNS = [
    ("Title accuracy", "title_accuracy", ".1%"),
    ("Automated", "automation_coverage", ".1%"),
    ("Automated title accuracy", "auto_title_accuracy", ".1%"),
    ("Errors caught by review", "errors_caught", ".1%"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    test = load("test", args.data)
    champion = Path("artifacts/champion/meta.json")
    champion_version = read_meta(champion.parent)["version"] if champion.exists() else None

    rows = []
    for directory in sorted(args.models.iterdir()):
        if not (directory / "meta.json").exists():
            continue
        report = evaluate(Assessor.from_artifact(directory), test)
        name = read_meta(directory)["version"]
        rows.append((name + (" (champion)" if name == champion_version else ""), report))

    decisions = rows[0][1]["title"]["decisions"] if rows else 0
    print(f"{len(test)} narratives, {len({s.person_id for s in test})} people, {decisions} title decisions\n")
    for title, columns, pick in (
        ("Skill level", COLUMNS, lambda r: r),
        ("Title", TITLE_COLUMNS, lambda r: r["title"]),
    ):
        print(f"{title}\n")
        print("| Model | " + " | ".join(label for label, _, _ in columns) + " |")
        print("|---|" + "---|" * len(columns))
        for name, report in rows:
            values = pick(report)
            print(f"| {name} | " + " | ".join(format(values[key], fmt) for _, key, fmt in columns) + " |")
        print()


if __name__ == "__main__":
    main()
