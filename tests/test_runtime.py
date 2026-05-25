import numpy as np

from forecaster.models.runtime import RuntimeModel


def _data(n=200, dim=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    y = X[:, 0] * 10 + rng.standard_normal(n).astype(np.float32)
    return X, y


def test_runtime_fit_predict_returns_array():
    X_train, y_train = _data(150)
    X_val, y_val = _data(50, seed=1)
    m = RuntimeModel(n_estimators=10, max_depth=3)
    metrics = m.fit(X_train, y_train, X_val, y_val)
    assert "rmse" in metrics
    pred = m.predict(X_train[:5])
    assert pred.shape == (5,)


def test_runtime_save_and_load(tmp_path):
    X_train, y_train = _data(100)
    X_val, y_val = _data(20, seed=1)
    m = RuntimeModel(n_estimators=10, max_depth=3)
    m.fit(X_train, y_train, X_val, y_val)
    p = tmp_path / "rt.json"
    m.save(p)
    loaded = RuntimeModel.load(p)
    np.testing.assert_allclose(m.predict(X_train[:5]), loaded.predict(X_train[:5]))


def test_runtime_name():
    assert RuntimeModel().name == "runtime"
