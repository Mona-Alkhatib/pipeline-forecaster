"""FastAPI service for runtime + failure predictions."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI

from forecaster.models_types import PredictRequest, PredictResponse


@dataclass
class ServiceState:
    runtime_model: Any
    failure_model: Any
    feature_pipeline: Any
    actuals_path: Path | None = None


def _ensure_actuals_table(path: Path) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS actuals (
                ts INTEGER DEFAULT (strftime('%s','now')),
                dag_id TEXT,
                task_id TEXT,
                actual_duration_seconds REAL,
                actual_failed INTEGER
            )
            """
        )
        con.commit()
    finally:
        con.close()


def build_app(state: ServiceState) -> FastAPI:
    app = FastAPI(title="pipeline-forecaster")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        df = pd.DataFrame([req.model_dump(mode="json")])
        X = state.feature_pipeline.transform(df)
        rt = float(state.runtime_model.predict(X)[0])
        fp = float(state.failure_model.predict_proba(X)[0])
        version = (
            f"runtime={getattr(state.runtime_model, 'version', 'unknown')},"
            f"failure={getattr(state.failure_model, 'version', 'unknown')}"
        )
        return PredictResponse(
            expected_duration_seconds=rt,
            p_failure=fp,
            model_version=version,
        )

    @app.post("/admin/log-actual")
    def log_actual(payload: dict) -> dict[str, str]:
        if state.actuals_path is None:
            return {"status": "no_log_configured"}
        _ensure_actuals_table(state.actuals_path)
        con = sqlite3.connect(str(state.actuals_path))
        try:
            con.execute(
                "INSERT INTO actuals (dag_id, task_id, actual_duration_seconds, actual_failed) "
                "VALUES (?, ?, ?, ?)",
                (
                    payload.get("dag_id"),
                    payload.get("task_id"),
                    payload.get("actual_duration_seconds"),
                    int(bool(payload.get("actual_failed"))),
                ),
            )
            con.commit()
        finally:
            con.close()
        return {"status": "logged"}

    @app.get("/admin/registry")
    def admin_registry() -> dict[str, Any]:
        return {
            "runtime_version": getattr(state.runtime_model, "version", "unknown"),
            "failure_version": getattr(state.failure_model, "version", "unknown"),
        }

    return app


def load_from_mlflow() -> ServiceState:
    """Load both Production models from MLflow registry.

    Uses the MLflow 3.x artifact layout: models are stored as directories
    named after the model (e.g. `runtime/`, `failure/`) — not single `.json`
    files. Feature pipeline is logged as a regular artifact named
    `feature_pipeline.pkl`.
    """
    import mlflow
    import mlflow.xgboost
    from mlflow.tracking import MlflowClient

    from forecaster.features import FeaturePipeline
    from forecaster.models.failure import FailureModel
    from forecaster.models.runtime import RuntimeModel

    client = MlflowClient()

    def latest_production(name: str):
        versions = client.get_latest_versions(name=name, stages=["Production"])
        if not versions:
            raise RuntimeError(f"No Production model for '{name}' — run train + promote first")
        return versions[0]

    rt_v = latest_production("runtime")
    fl_v = latest_production("failure")

    rt_dir = mlflow.artifacts.download_artifacts(run_id=rt_v.run_id, artifact_path="runtime")
    fl_dir = mlflow.artifacts.download_artifacts(run_id=fl_v.run_id, artifact_path="failure")
    fp_path = mlflow.artifacts.download_artifacts(
        run_id=rt_v.run_id, artifact_path="feature_pipeline.pkl"
    )

    rt_booster = mlflow.xgboost.load_model(rt_dir)
    fl_booster = mlflow.xgboost.load_model(fl_dir)

    rt_model = RuntimeModel()
    rt_model._model = rt_booster  # type: ignore[attr-defined]
    rt_model.version = rt_v.version  # type: ignore[attr-defined]
    fl_model = FailureModel()
    fl_model._model = fl_booster  # type: ignore[attr-defined]
    fl_model.version = fl_v.version  # type: ignore[attr-defined]
    fp = FeaturePipeline.load(Path(fp_path))

    return ServiceState(
        runtime_model=rt_model,
        failure_model=fl_model,
        feature_pipeline=fp,
        actuals_path=Path("actuals.db"),
    )


def app_factory() -> FastAPI:
    """uvicorn entry point with --factory."""
    return build_app(load_from_mlflow())
