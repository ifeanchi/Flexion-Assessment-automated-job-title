"""Train, calibrate, evaluate, track and (if it passes the gate) promote a model.

    python -m titling.train --model tfidf
    python -m titling.train --model encoder --head coral
    python -m titling.train --model encoder --head softmax --base distilroberta-base

Every run is logged to MLflow. A run is promoted to "champion", the model the
API serves, only if it passes the evaluation gate and is not worse than the
current champion.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .calibration import TemperatureCalibrator
from .classifiers.base import read_meta, write_meta
from .classifiers.tfidf import TfidfClassifier
from .data.synthetic import LEVEL_NAMES, Sample, load
from .evaluate import evaluate, flatten
from .metrics import level_metrics
from .pipeline import Assessor

ARTIFACTS = Path("artifacts")
CHAMPION = ARTIFACTS / "champion"
REGISTERED_NAME = "skill-classifier"

# The gate. A candidate must clear every bar on the held-out test set.
GATE = {
    "qwk": (">=", 0.85),
    "severe_error_rate": ("<=", 0.02),
    "ece": ("<=", 0.05),
    "unrateable_f1": (">=", 0.90),
    "auto_title_accuracy": (">=", 0.90),
    # Added after the first encoders passed every bar above while the review
    # gate was catching only 40% of their title errors. A model must be wrong
    # in ways the gate can see.
    "errors_caught": (">=", 0.50),
}
# And must not be meaningfully worse than the model it would replace.
CHAMPION_METRIC, CHAMPION_TOLERANCE = "qwk", 0.005


def ranks(samples: list[Sample]) -> list[int | None]:
    return [LEVEL_NAMES.index(s.level) if s.level is not None else None for s in samples]


def items(samples: list[Sample]) -> list[tuple[str, str]]:
    return [(s.skill_id, s.text) for s in samples]


def fit_calibrator(classifier, val: list[Sample]) -> TemperatureCalibrator:
    rated = [s for s in val if s.sufficient]
    raw, _ = classifier.predict(items(rated))
    return TemperatureCalibrator.fit(raw, np.array(ranks(rated)))


def check_gate(metrics: dict[str, float]) -> list[str]:
    failures = []
    for name, (op, bar) in GATE.items():
        value = metrics[name]
        if value != value:
            continue  # NaN: undefined on this test set, e.g. no title errors to catch
        ok = value >= bar if op == ">=" else value <= bar
        if not ok:
            failures.append(f"{name}={value:.4f} (needs {op} {bar})")
    if (CHAMPION / "meta.json").exists():
        current = read_meta(CHAMPION)["metrics"][CHAMPION_METRIC]
        if metrics[CHAMPION_METRIC] < current - CHAMPION_TOLERANCE:
            failures.append(
                f"{CHAMPION_METRIC}={metrics[CHAMPION_METRIC]:.4f} is below the champion's {current:.4f}"
            )
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=["tfidf", "encoder", "ensemble"], required=True)
    parser.add_argument("--members", type=Path, nargs="+", help="ensemble: artifact directories to average")
    parser.add_argument("--weights", type=float, nargs="+", help="ensemble: one weight per member (default equal)")
    parser.add_argument("--base", default="distilroberta-base", help="pre-trained encoder to fine-tune")
    parser.add_argument("--head", choices=["coral", "softmax"], default="coral")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args()

    train, val, test = (load(split, args.data) for split in ("train", "val", "test"))
    stamp = time.strftime("%Y%m%d-%H%M%S")
    history: list[dict] = []

    started = time.perf_counter()
    if args.model == "tfidf":
        name = f"tfidf-{stamp}"
        params = {"model": "tfidf", "ngram_range": "1-2"}
        classifier = TfidfClassifier.train(items(train), ranks(train), version=name)
    elif args.model == "ensemble":
        from .classifiers.ensemble import EnsembleClassifier

        if not args.members or len(args.members) < 2:
            parser.error("--model ensemble needs at least two --members")
        weights = args.weights or [1.0] * len(args.members)
        name = f"ensemble-{stamp}"
        params = {
            "model": "ensemble",
            "members": ", ".join(read_meta(m)["version"] for m in args.members),
            "weights": ", ".join(f"{w:g}" for w in weights),
        }
        # Nothing is trained here: the members are already fitted. Only the
        # calibrator below is fitted, on validation data.
        classifier = EnsembleClassifier.from_artifacts(args.members, weights, version=name)
    else:
        from .classifiers.encoder import EncoderConfig, train_encoder

        config = EncoderConfig(base=args.base, head=args.head, epochs=args.epochs, lr=args.lr)
        name = f"{args.base.split('/')[-1]}-{args.head}-{stamp}"
        params = {"model": "encoder", **config.__dict__}
        val_rated = [s for s in val if s.sufficient]
        val_y = np.array(ranks(val_rated))

        def on_epoch(epoch: int, train_loss: float, clf) -> float:
            raw, _ = clf.predict(items(val_rated))
            qwk = level_metrics(val_y, raw)["qwk"]
            history.append({"epoch": epoch, "train_loss": train_loss, "val_qwk": qwk})
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_qwk={qwk:.4f}")
            return qwk

        classifier = train_encoder(items(train), ranks(train), config, version=name, on_epoch=on_epoch)
    train_seconds = time.perf_counter() - started

    calibrator = fit_calibrator(classifier, val)
    assessor = Assessor(classifier=classifier, calibrator=calibrator)
    report = evaluate(assessor, test)
    metrics = flatten(report)
    metrics["train_seconds"] = train_seconds
    metrics["temperature"] = calibrator.temperature

    directory = ARTIFACTS / "models" / name
    classifier.save(directory)
    write_meta(
        directory,
        kind=args.model,
        version=name,
        temperature=calibrator.temperature,
        taxonomy_version=assessor.taxonomy.version,
        params=params,
        metrics=metrics,
        train_rows=len(train),
        test_rows=len(test),
    )
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{name}")
    for key in ("accuracy", "macro_f1", "qwk", "mae", "severe_error_rate", "ece_uncalibrated", "ece",
                "unrateable_f1", "title_accuracy", "automation_coverage", "auto_title_accuracy",
                "reviewed_title_accuracy", "errors_caught"):
        print(f"  {key:26s} {metrics[key]:.4f}")

    failures = check_gate(metrics)
    promoted = not failures and not args.no_promote
    print("\ngate: " + ("passed" if not failures else "FAILED\n  " + "\n  ".join(failures)))

    if not args.no_mlflow:
        from .tracking import log_run

        log_run(name, params, metrics, history, directory, promoted, REGISTERED_NAME)

    if promoted:
        if CHAMPION.exists():
            shutil.rmtree(CHAMPION)
        shutil.copytree(directory, CHAMPION)
        print(f"promoted {name} to {CHAMPION}")


if __name__ == "__main__":
    main()
