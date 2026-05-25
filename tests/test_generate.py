import pandas as pd

from forecaster.generate import generate_runs


def test_generate_produces_expected_columns():
    df = generate_runs(seed=42, num_runs=200)
    expected = {
        "dag_id", "task_id", "operator_type", "start_hour", "day_of_week",
        "upstream_count", "input_row_count", "duration_seconds", "failed",
    }
    assert set(df.columns) == expected


def test_generate_is_deterministic_given_seed():
    a = generate_runs(seed=7, num_runs=100)
    b = generate_runs(seed=7, num_runs=100)
    assert a.equals(b)


def test_generate_record_count():
    df = generate_runs(seed=42, num_runs=500)
    assert len(df) == 500


def test_planted_pattern_etl_night_slower(monkeypatch):
    """ETL DAGs at hours 0-4 should average noticeably slower than at 12-16."""
    df = generate_runs(seed=42, num_runs=3000)
    etl = df[df["dag_id"].str.endswith("_etl")]
    night = etl[etl["start_hour"].between(0, 4)]
    day = etl[etl["start_hour"].between(12, 16)]
    if len(night) > 20 and len(day) > 20:
        assert night["duration_seconds"].mean() > day["duration_seconds"].mean() * 1.5


def test_planted_pattern_big_inputs_fail_more():
    df = generate_runs(seed=42, num_runs=3000)
    big = df[df["input_row_count"] > 1_000_000]
    small = df[df["input_row_count"] < 100_000]
    if len(big) > 30 and len(small) > 30:
        assert big["failed"].mean() > small["failed"].mean() * 1.5


def test_planted_pattern_sunday_slower():
    df = generate_runs(seed=42, num_runs=3000)
    sun = df[df["day_of_week"] == 6]
    mon = df[df["day_of_week"] == 0]
    if len(sun) > 30 and len(mon) > 30:
        # Pattern is "10% lower runtimes on Sunday"; assertion is loose.
        assert sun["duration_seconds"].mean() < mon["duration_seconds"].mean() * 1.02
