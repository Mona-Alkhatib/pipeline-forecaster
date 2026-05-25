import numpy as np
from fastapi.testclient import TestClient

from forecaster.service import ServiceState, build_app


class _StubRuntime:
    name = "runtime"
    version = "rt_v1"

    def predict(self, X):
        return np.array([100.0])


class _StubFailure:
    name = "failure"
    version = "f_v1"

    def predict_proba(self, X):
        return np.array([0.12])


class _StubFP:
    def transform(self, df):
        import numpy as np
        return np.zeros((1, 8), dtype=np.float32)


def _state(actuals_path=None) -> ServiceState:
    return ServiceState(
        runtime_model=_StubRuntime(),
        failure_model=_StubFailure(),
        feature_pipeline=_StubFP(),
        actuals_path=actuals_path,
    )


def test_healthz_returns_ok():
    app = build_app(_state())
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_runtime_and_failure():
    app = build_app(_state())
    client = TestClient(app)
    payload = {
        "dag_id": "user_etl",
        "task_id": "load",
        "operator_type": "PythonOperator",
        "start_hour": 3,
        "day_of_week": 2,
        "upstream_count": 5,
        "input_row_count": 10000,
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["expected_duration_seconds"] == 100.0
    assert body["p_failure"] == 0.12
    assert body["model_version"]


def test_predict_rejects_invalid_payload():
    app = build_app(_state())
    client = TestClient(app)
    r = client.post("/predict", json={"dag_id": "x"})
    assert r.status_code == 422


def test_log_actual_records_actual(tmp_path):
    actuals = tmp_path / "actuals.db"
    app = build_app(_state(actuals_path=actuals))
    client = TestClient(app)
    r = client.post(
        "/admin/log-actual",
        json={
            "dag_id": "user_etl",
            "task_id": "load",
            "actual_duration_seconds": 130.0,
            "actual_failed": False,
        },
    )
    assert r.status_code == 200
    import sqlite3
    con = sqlite3.connect(actuals)
    n = con.execute("SELECT COUNT(*) FROM actuals").fetchone()[0]
    con.close()
    assert n == 1
