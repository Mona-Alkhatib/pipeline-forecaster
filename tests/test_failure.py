import numpy as np

from forecaster.models.failure import FailureModel


def _data(n=200, dim=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, dim)).astype(np.float32)
    # Linear decision boundary on the first feature.
    y = (X[:, 0] > 0).astype(int)
    return X, y


def test_failure_fit_predict_proba():
    X_train, y_train = _data(200)
    X_val, y_val = _data(50, seed=1)
    m = FailureModel(n_estimators=20, max_depth=3)
    metrics = m.fit(X_train, y_train, X_val, y_val)
    assert "auc_roc" in metrics
    proba = m.predict_proba(X_train[:5])
    assert proba.shape == (5,)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_failure_predict_returns_binary():
    X_train, y_train = _data(200)
    X_val, y_val = _data(50, seed=1)
    m = FailureModel(n_estimators=20, max_depth=3)
    m.fit(X_train, y_train, X_val, y_val)
    pred = m.predict(X_train[:10])
    assert pred.shape == (10,)
    assert set(np.unique(pred).tolist()).issubset({0, 1})


def test_failure_save_and_load(tmp_path):
    X_train, y_train = _data(100)
    X_val, y_val = _data(20, seed=1)
    m = FailureModel(n_estimators=10, max_depth=3)
    m.fit(X_train, y_train, X_val, y_val)
    p = tmp_path / "f.json"
    m.save(p)
    loaded = FailureModel.load(p)
    np.testing.assert_allclose(m.predict_proba(X_train[:5]), loaded.predict_proba(X_train[:5]))


def test_failure_name():
    assert FailureModel().name == "failure"
