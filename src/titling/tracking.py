"""MLflow experiment tracking and model registry.

Tracking and the registry share one local SQLite database, so the project runs
with no server. Pointing MLFLOW_TRACKING_URI at a shared server is the only
change needed for a team.

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "skill-classifier"


def log_run(
    name: str,
    params: dict,
    metrics: dict[str, float],
    history: list[dict],
    artifact_dir: Path,
    promoted: bool,
    registered_name: str,
) -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})  # skip NaN
        for row in history:
            mlflow.log_metrics(
                {"train_loss": row["train_loss"], "val_qwk": row["val_qwk"]}, step=row["epoch"]
            )
        mlflow.log_artifacts(str(artifact_dir), artifact_path="model")
        mlflow.set_tag("gate", "passed" if promoted else "not promoted")

        # Every run that reaches here is registered as a version; only a run
        # that passed the gate gets the alias that serving follows.
        try:
            client.create_registered_model(registered_name)
        except MlflowException:
            pass  # already exists
        version = client.create_model_version(
            name=registered_name,
            source=f"{run.info.artifact_uri}/model",
            run_id=run.info.run_id,
        )
        if promoted:
            client.set_registered_model_alias(registered_name, "champion", version.version)
        print(f"mlflow: run {run.info.run_id}, {registered_name} v{version.version}"
              + (" -> champion" if promoted else ""))
