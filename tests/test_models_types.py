import pytest
from pydantic import ValidationError

from forecaster.models_types import (
    OperatorType,
    PredictRequest,
    PredictResponse,
    PromotionDecision,
    RunRecord,
)


def test_operator_type_values():
    assert {o.value for o in OperatorType} == {
        "BashOperator",
        "PythonOperator",
        "SQLOperator",
        "SparkSubmitOperator",
        "KubernetesPodOperator",
    }


def test_run_record_basic():
    r = RunRecord(
        dag_id="user_etl",
        task_id="load",
        operator_type=OperatorType.PYTHON,
        start_hour=3,
        day_of_week=2,
        upstream_count=5,
        input_row_count=10_000,
        duration_seconds=120.5,
        failed=False,
    )
    assert r.dag_id == "user_etl"


def test_run_record_rejects_out_of_range_start_hour():
    with pytest.raises(ValidationError):
        RunRecord(
            dag_id="x",
            task_id="y",
            operator_type=OperatorType.PYTHON,
            start_hour=24,
            day_of_week=0,
            upstream_count=0,
            input_row_count=1,
            duration_seconds=1.0,
            failed=False,
        )


def test_predict_request_basic():
    req = PredictRequest(
        dag_id="user_etl",
        task_id="load",
        operator_type=OperatorType.PYTHON,
        start_hour=3,
        day_of_week=2,
        upstream_count=5,
        input_row_count=10_000,
    )
    assert req.dag_id == "user_etl"


def test_predict_response_basic():
    r = PredictResponse(
        expected_duration_seconds=120.5,
        p_failure=0.04,
        model_version="run_abc",
    )
    assert r.p_failure == 0.04


def test_promotion_decision_basic():
    d = PromotionDecision(
        promoted=True,
        reasons={"runtime": "passed", "failure": "passed"},
        champion_metrics={"rmse": 50.0, "f1": 0.7},
        challenger_metrics={"rmse": 45.0, "f1": 0.75},
    )
    assert d.promoted is True
