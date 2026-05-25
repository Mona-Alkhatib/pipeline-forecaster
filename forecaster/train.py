"""Train both models and log to MLflow.

Each model gets its own run with params, metrics, and artifacts logged.
After fitting, the model is registered to MLflow's Model Registry at
stage "Staging" (not yet Production — that happens in promote.py).
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import mlflow.xgboost
import pandas as pd

from forecaster.features import FeaturePipeline
from forecaster.models.failure import FailureModel
from forecaster.models.runtime import RuntimeModel

EXPERIMENT_NAME = "pipeline-forecaster"
REGISTERED_MODELS = ("runtime", "failure")


def _ensure_experiment() -> None:
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _register(model_name: str, run_id: str) -> str:
    """Register the MLflow model from a run as a new version in stage Staging."""
    client = mlflow.tracking.MlflowClient()
    model_uri = f"runs:/{run_id}/{model_name}"
    version = mlflow.register_model(model_uri=model_uri, name=model_name)
    client.transition_model_version_stage(
        name=model_name, version=version.version, stage="Staging"
    )
    return version.version


def _train_one(
    *,
    model_name: str,
    model_class: type,
    params: dict[str, Any],
    X_train,
    y_train,
    X_val,
    y_val,
    feature_pipeline: FeaturePipeline,
) -> dict[str, Any]:
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_param("model", model_name)
        for k, v in params.items():
            mlflow.log_param(k, v)

        t0 = time.perf_counter()
        instance = model_class(**params)
        metrics = instance.fit(X_train, y_train, X_val, y_val)
        elapsed = time.perf_counter() - t0

        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        mlflow.log_metric("training_seconds", elapsed)

        # Log the XGBoost model in MLflow model format so it can be registered.
        assert instance._model is not None
        mlflow.xgboost.log_model(instance._model, name=model_name)

        # Also log the feature pipeline as a plain artifact.
        with tempfile.TemporaryDirectory() as td:
            fp_path = Path(td) / "feature_pipeline.pkl"
            feature_pipeline.save(fp_path)
            mlflow.log_artifact(str(fp_path))

        registered_version = _register(model_name, run.info.run_id)

        return {
            "run_id": run.info.run_id,
            "metrics": metrics,
            "training_seconds": elapsed,
            "registered_version": registered_version,
        }


def train_both(
    *,
    df: pd.DataFrame,
    runtime_params: dict[str, Any] | None = None,
    failure_params: dict[str, Any] | None = None,
    tracking_uri: str | None = None,
    val_fraction: float = 0.2,
) -> dict[str, dict[str, Any]]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    _ensure_experiment()

    n = len(df)
    cut = int(n * (1 - val_fraction))
    train_df, val_df = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)

    fp = FeaturePipeline()
    fp.fit(train_df, train_df["duration_seconds"].to_numpy())
    X_train = fp.transform(train_df)
    X_val = fp.transform(val_df)

    out: dict[str, dict[str, Any]] = {}
    out["runtime"] = _train_one(
        model_name="runtime",
        model_class=RuntimeModel,
        params=runtime_params or {},
        X_train=X_train,
        y_train=train_df["duration_seconds"].to_numpy(),
        X_val=X_val,
        y_val=val_df["duration_seconds"].to_numpy(),
        feature_pipeline=fp,
    )
    out["failure"] = _train_one(
        model_name="failure",
        model_class=FailureModel,
        params=failure_params or {},
        X_train=X_train,
        y_train=train_df["failed"].astype(int).to_numpy(),
        X_val=X_val,
        y_val=val_df["failed"].astype(int).to_numpy(),
        feature_pipeline=fp,
    )
    return out
