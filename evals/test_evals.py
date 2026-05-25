"""Three-layer eval harness.

Layer 1: model accuracy thresholds (RMSE/MAPE/AUC/F1).
Layer 2: pattern recovery — does the model predict the planted patterns?
Layer 3: promotion gate behavior on three scenarios.

Slow: trains XGBoost models. Skipped unless FORECASTER_RUN_EVALS=1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evals.conftest import RUN_EVALS, load_fixture
from forecaster.eval import compute_classification, compute_regression
from forecaster.features import FeaturePipeline
from forecaster.models.failure import FailureModel
from forecaster.models.runtime import RuntimeModel
from forecaster.promote import decide_promotion

R2_THRESHOLD = 0.60
MAPE_THRESHOLD = 0.20
AUC_THRESHOLD = 0.80
F1_THRESHOLD = 0.65


def _train_models(train_df: pd.DataFrame, val_df: pd.DataFrame):
    fp = FeaturePipeline()
    fp.fit(train_df, train_df["duration_seconds"].to_numpy())
    X_train = fp.transform(train_df)
    X_val = fp.transform(val_df)
    rt = RuntimeModel(n_estimators=100, max_depth=5, random_state=7)
    rt.fit(X_train, train_df["duration_seconds"].to_numpy(),
           X_val, val_df["duration_seconds"].to_numpy())
    fl = FailureModel(n_estimators=100, max_depth=5, random_state=7)
    fl.fit(X_train, train_df["failed"].astype(int).to_numpy(),
           X_val, val_df["failed"].astype(int).to_numpy())
    return fp, rt, fl


def _row(**kwargs) -> pd.DataFrame:
    base = {
        "dag_id": "user_etl",
        "task_id": "load",
        "operator_type": "BashOperator",
        "start_hour": 12,
        "day_of_week": 1,
        "upstream_count": 3,
        "input_row_count": 10_000,
    }
    base.update(kwargs)
    return pd.DataFrame([base])


# ─── LAYER 1 ─────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not RUN_EVALS, reason="set FORECASTER_RUN_EVALS=1")
def test_layer1_accuracy():
    train, test, _ = load_fixture("benchmark_v1")
    cut = int(len(train) * 0.8)
    train_split, val_split = train.iloc[:cut], train.iloc[cut:]
    fp, rt, fl = _train_models(train_split, val_split)

    X_test = fp.transform(test)
    rt_metrics = compute_regression(
        y_true=test["duration_seconds"].to_numpy(),
        y_pred=rt.predict(X_test),
    )
    fl_metrics = compute_classification(
        y_true=test["failed"].astype(int).to_numpy(),
        y_proba=fl.predict_proba(X_test),
    )
    print(f"\nLayer 1: rt={rt_metrics}\nfl={fl_metrics}")
    assert rt_metrics["r2"] >= R2_THRESHOLD
    assert rt_metrics["mape"] <= MAPE_THRESHOLD
    assert fl_metrics["auc_roc"] >= AUC_THRESHOLD
    assert fl_metrics["f1"] >= F1_THRESHOLD


# ─── LAYER 2 ─────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not RUN_EVALS, reason="set FORECASTER_RUN_EVALS=1")
def test_layer2_pattern_etl_night_slower():
    train, _, _ = load_fixture("benchmark_v1")
    cut = int(len(train) * 0.8)
    fp, rt, _ = _train_models(train.iloc[:cut], train.iloc[cut:])

    night_pred = rt.predict(fp.transform(_row(dag_id="user_etl", start_hour=3)))[0]
    day_pred = rt.predict(fp.transform(_row(dag_id="user_etl", start_hour=14)))[0]
    print(f"\nETL night={night_pred:.1f}, day={day_pred:.1f}")
    assert night_pred > day_pred * 1.5


@pytest.mark.skipif(not RUN_EVALS, reason="set FORECASTER_RUN_EVALS=1")
def test_layer2_pattern_big_inputs_fail_more():
    train, _, _ = load_fixture("benchmark_v1")
    cut = int(len(train) * 0.8)
    fp, _, fl = _train_models(train.iloc[:cut], train.iloc[cut:])

    big = fl.predict_proba(fp.transform(_row(input_row_count=10_000_000)))[0]
    small = fl.predict_proba(fp.transform(_row(input_row_count=1_000)))[0]
    print(f"\nFailure: big={big:.3f}, small={small:.3f}")
    assert big > small * 1.5


@pytest.mark.skipif(not RUN_EVALS, reason="set FORECASTER_RUN_EVALS=1")
def test_layer2_pattern_sunday_slower():
    train, _, _ = load_fixture("benchmark_v1")
    cut = int(len(train) * 0.8)
    fp, rt, _ = _train_models(train.iloc[:cut], train.iloc[cut:])

    sun = rt.predict(fp.transform(_row(day_of_week=6)))[0]
    mon = rt.predict(fp.transform(_row(day_of_week=0)))[0]
    print(f"\nSun={sun:.1f}, Mon={mon:.1f}")
    assert sun < mon


# ─── LAYER 3 ─────────────────────────────────────────────────────────────────

def test_layer3_gate_promotes_strictly_better_challenger():
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 80.0, "failure_f1": 0.80},
    )
    assert decision.promoted is True


def test_layer3_gate_rejects_strictly_worse_challenger():
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 200.0, "failure_f1": 0.50},
    )
    assert decision.promoted is False


def test_layer3_gate_rejects_within_tolerance():
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 99.0, "failure_f1": 0.705},
    )
    assert decision.promoted is False
