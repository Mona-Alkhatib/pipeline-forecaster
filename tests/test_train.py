import mlflow
import numpy as np

from forecaster.generate import generate_runs
from forecaster.train import REGISTERED_MODELS, train_both


def test_train_both_registers_to_staging(tmp_path, monkeypatch):
    tracking = f"sqlite:///{tmp_path / 'mlruns.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking)
    mlflow.set_tracking_uri(tracking)

    df = generate_runs(seed=11, num_runs=400)
    result = train_both(
        df=df,
        runtime_params={"n_estimators": 10, "max_depth": 3},
        failure_params={"n_estimators": 10, "max_depth": 3},
        tracking_uri=tracking,
    )
    assert "runtime" in result and "failure" in result
    for name in REGISTERED_MODELS:
        assert result[name]["run_id"]
        assert result[name]["registered_version"]

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking)
    for name in REGISTERED_MODELS:
        versions = client.get_latest_versions(name=name, stages=["Staging"])
        assert len(versions) >= 1
