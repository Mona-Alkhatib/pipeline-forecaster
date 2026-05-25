"""Synthetic Airflow run records with planted patterns.

Patterns planted into the generator:
1. ETL DAGs (name ends with "_etl") at hours 0-4 are 2× slower.
2. DAGs depending on the "users" table fail 5% more often.
3. Sundays (day_of_week == 6) have 10% lower mean runtimes.
4. input_row_count > 1M runs fail 3× more often.
5. SQLOperator is 30% slower than BashOperator on the same DAG.

Deterministic given a seed.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from forecaster.models_types import OperatorType


class DagDefinition(NamedTuple):
    dag_id: str
    task_ids: list[str]
    base_duration_seconds: float
    base_failure_rate: float
    depends_on_users: bool


DAG_DEFINITIONS: list[DagDefinition] = [
    DagDefinition("user_etl", ["extract", "transform", "load"], 120.0, 0.02, True),
    DagDefinition("orders_etl", ["extract", "transform", "load"], 180.0, 0.03, False),
    DagDefinition("events_etl", ["consume", "aggregate"], 90.0, 0.04, False),
    DagDefinition("payments_summary", ["compute"], 60.0, 0.02, False),
    DagDefinition("dim_users", ["build"], 30.0, 0.01, True),
    DagDefinition("fct_revenue", ["build"], 240.0, 0.05, False),
    DagDefinition("ml_features", ["build_features"], 300.0, 0.06, True),
    DagDefinition("ml_train", ["train"], 600.0, 0.08, False),
    DagDefinition("alerting", ["fire_alerts"], 15.0, 0.01, False),
    DagDefinition("data_quality", ["check"], 45.0, 0.02, False),
]

OPERATOR_TYPES: list[str] = [op.value for op in OperatorType]

OPERATOR_RUNTIME_MULTIPLIER: dict[str, float] = {
    OperatorType.BASH.value: 1.0,
    OperatorType.PYTHON.value: 1.1,
    OperatorType.SQL.value: 1.3,           # planted pattern 5
    OperatorType.SPARK.value: 1.5,
    OperatorType.K8S.value: 1.2,
}


def _sample_run(rng: np.random.Generator, dag_def: DagDefinition) -> dict:
    task_id = rng.choice(dag_def.task_ids)
    operator = rng.choice(OPERATOR_TYPES)
    start_hour = int(rng.integers(0, 24))
    day_of_week = int(rng.integers(0, 7))
    upstream_count = int(rng.integers(0, 10))
    input_row_count = int(rng.lognormal(mean=10.0, sigma=1.8))  # ~1k-10M

    duration = dag_def.base_duration_seconds

    # Pattern 1: ETL at night 2× slower
    if dag_def.dag_id.endswith("_etl") and 0 <= start_hour <= 4:
        duration *= 2.0

    # Pattern 3: Sundays 10% lower runtime
    if day_of_week == 6:
        duration *= 0.9

    # Pattern 5: operator effect
    duration *= OPERATOR_RUNTIME_MULTIPLIER[operator]

    # General noise
    duration *= rng.lognormal(mean=0.0, sigma=0.15)

    failure_prob = dag_def.base_failure_rate
    # Pattern 2: depends_on_users adds 5% failure
    if dag_def.depends_on_users:
        failure_prob += 0.05
    # Pattern 4: big inputs fail 3× more
    if input_row_count > 1_000_000:
        failure_prob *= 3.0

    failed = bool(rng.random() < failure_prob)

    if failed:
        # Failed runs are usually shorter (early crash)
        duration *= rng.uniform(0.1, 0.7)

    return {
        "dag_id": dag_def.dag_id,
        "task_id": task_id,
        "operator_type": operator,
        "start_hour": start_hour,
        "day_of_week": day_of_week,
        "upstream_count": upstream_count,
        "input_row_count": input_row_count,
        "duration_seconds": float(duration),
        "failed": failed,
    }


def generate_runs(*, seed: int, num_runs: int = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [
        _sample_run(rng, DAG_DEFINITIONS[int(rng.integers(0, len(DAG_DEFINITIONS)))])
        for _ in range(num_runs)
    ]
    return pd.DataFrame(rows)
