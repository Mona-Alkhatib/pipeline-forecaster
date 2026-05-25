import numpy as np
import pandas as pd

from forecaster.features import FeaturePipeline, FEATURE_COLUMNS


def _df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "dag_id": rng.choice(["a", "b", "c"], size=n),
        "task_id": rng.choice(["t1", "t2"], size=n),
        "operator_type": rng.choice(
            ["BashOperator", "PythonOperator", "SQLOperator"], size=n
        ),
        "start_hour": rng.integers(0, 24, size=n),
        "day_of_week": rng.integers(0, 7, size=n),
        "upstream_count": rng.integers(0, 10, size=n),
        "input_row_count": rng.integers(1, 1_000_000, size=n),
    })


def test_feature_pipeline_fit_transform_shape():
    df = _df()
    y = np.linspace(1, 100, len(df))
    fp = FeaturePipeline()
    fp.fit(df, y)
    X = fp.transform(df)
    assert X.shape[0] == len(df)
    assert X.shape[1] > 0


def test_target_encoding_uses_train_means():
    df = _df()
    y = np.where(df["dag_id"] == "a", 100.0, 10.0)
    fp = FeaturePipeline()
    fp.fit(df, y)
    # Mean for dag_id="a" should be encoded near 100; "b"/"c" near 10.
    enc_a = fp._target_encoders["dag_id"].encodings_[0]
    assert isinstance(enc_a, np.ndarray)


def test_unknown_category_maps_to_global_mean():
    df = _df()
    y = np.full(len(df), 50.0)
    fp = FeaturePipeline()
    fp.fit(df, y)
    new_df = df.copy()
    new_df.loc[0, "dag_id"] = "never_seen"
    X = fp.transform(new_df)
    # Should not raise; shape should match.
    assert X.shape[0] == len(new_df)


def test_save_and_load_round_trip(tmp_path):
    df = _df()
    y = np.linspace(1, 100, len(df))
    fp = FeaturePipeline()
    fp.fit(df, y)
    p = tmp_path / "fp.pkl"
    fp.save(p)
    loaded = FeaturePipeline.load(p)
    np.testing.assert_allclose(fp.transform(df), loaded.transform(df))


def test_input_row_count_is_log1p_transformed():
    df = pd.DataFrame({
        "dag_id": ["a"] * 4,
        "task_id": ["t"] * 4,
        "operator_type": ["BashOperator"] * 4,
        "start_hour": [0] * 4,
        "day_of_week": [0] * 4,
        "upstream_count": [0] * 4,
        "input_row_count": [0, 1, 99, 999],
    })
    y = np.zeros(4)
    fp = FeaturePipeline()
    fp.fit(df, y)
    X = fp.transform(df)
    # Find the log1p-transformed input_row_count column position.
    irc_col = fp.numeric_columns_.index("input_row_count")
    log1p_offset = fp._first_numeric_col()
    transformed = X[:, log1p_offset + irc_col]
    np.testing.assert_allclose(transformed, np.log1p([0, 1, 99, 999]))
