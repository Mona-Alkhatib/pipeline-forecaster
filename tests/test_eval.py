import numpy as np
import pandas as pd

from forecaster.eval import compute_classification, compute_regression, per_dag_metrics


def test_compute_regression_basic():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([11.0, 19.0, 31.0, 41.0])
    m = compute_regression(y_true=y_true, y_pred=y_pred)
    assert m["rmse"] < 2.0
    assert m["mae"] < 2.0
    assert m["r2"] > 0.9
    assert m["mape"] < 0.1


def test_compute_classification_basic():
    y_true = np.array([0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    m = compute_classification(y_true=y_true, y_proba=proba)
    assert m["auc_roc"] > 0.9
    assert m["f1"] > 0.8
    assert m["pr_auc"] > 0.9
    assert 0 <= m["brier"] <= 0.25


def test_per_dag_metrics_splits_by_dag():
    df = pd.DataFrame({
        "dag_id": ["a", "a", "b", "b"],
        "actual_runtime": [10.0, 20.0, 100.0, 200.0],
        "predicted_runtime": [11.0, 19.0, 110.0, 190.0],
        "actual_failed": [0, 1, 0, 1],
        "predicted_failure_proba": [0.1, 0.9, 0.2, 0.8],
    })
    out = per_dag_metrics(df=df)
    assert "a" in out and "b" in out
    assert "runtime" in out["a"] and "failure" in out["a"]
