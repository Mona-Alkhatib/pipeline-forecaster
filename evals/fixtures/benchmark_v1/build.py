"""Generate the benchmark_v1 fixture deterministically.

Run once with: uv run python evals/fixtures/benchmark_v1/build.py
The output parquets + patterns are committed to the repo.
"""
from __future__ import annotations

import json
from pathlib import Path

from forecaster.generate import generate_runs

OUT = Path(__file__).parent

TRAIN_SEED = 1001
TEST_SEED = 2002

PATTERNS = {
    "etl_night_slowdown": "ETL DAGs at hours 0-4 are 2× slower",
    "users_dep_failure": "DAGs depending on users table fail 5% more",
    "sunday_speedup": "Sundays have 10% lower mean runtimes",
    "big_input_failure": "Inputs > 1M rows fail 3× more often",
    "sql_operator_slowdown": "SQLOperator is 30% slower than BashOperator",
}


def main() -> None:
    train_df = generate_runs(seed=TRAIN_SEED, num_runs=5000)
    test_df = generate_runs(seed=TEST_SEED, num_runs=2000)
    train_df.to_parquet(OUT / "train.parquet")
    test_df.to_parquet(OUT / "test.parquet")
    (OUT / "patterns.json").write_text(json.dumps(PATTERNS, indent=2))
    print(f"Wrote {len(train_df)} train, {len(test_df)} test, {len(PATTERNS)} patterns")


if __name__ == "__main__":
    main()
