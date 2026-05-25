"""Per-DAG eval metrics for both runtime and failure targets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def compute_regression(*, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # MAPE only on rows with y_true > 0 to avoid divide-by-zero.
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) if mask.any() else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def compute_classification(*, y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    y_pred = (y_proba >= 0.5).astype(int)
    auc_roc = (
        float(roc_auc_score(y_true, y_proba))
        if len(set(y_true.tolist())) > 1
        else 0.5
    )
    return {
        "auc_roc": auc_roc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def per_dag_metrics(*, df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Expects columns: dag_id, actual_runtime, predicted_runtime,
    actual_failed, predicted_failure_proba."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for dag_id, group in df.groupby("dag_id"):
        out[dag_id] = {
            "runtime": compute_regression(
                y_true=group["actual_runtime"].to_numpy(),
                y_pred=group["predicted_runtime"].to_numpy(),
            ),
            "failure": compute_classification(
                y_true=group["actual_failed"].astype(int).to_numpy(),
                y_proba=group["predicted_failure_proba"].to_numpy(),
            ),
        }
    return out
