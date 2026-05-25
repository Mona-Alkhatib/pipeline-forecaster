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
