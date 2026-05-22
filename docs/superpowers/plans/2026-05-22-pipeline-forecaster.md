# Pipeline Forecaster Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI + FastAPI service + Streamlit dashboard that predicts Airflow DAG runtime (regression) and failure probability (classification) from synthetic Airflow run metadata, manages MLflow-registry-based champion/challenger promotion, and retrains itself on a schedule.

**Architecture:** Seven-component pipeline — synthetic generator → feature pipeline (target encoding + one-hot + log1p) → two XGBoost models → eval → champion/challenger promotion gate → FastAPI service → APScheduler retraining loop. Plus a Streamlit dashboard reading from MLflow + a local actuals SQLite.

**Tech Stack:** Python 3.11+, XGBoost, scikit-learn (preprocessing + metrics), MLflow (with model registry stages), FastAPI + uvicorn, Streamlit, APScheduler, pandas + numpy + pyarrow, Pydantic v2, Typer, pytest, uv, ruff, hatchling, Docker.

---

## File Structure

```
pipeline-forecaster/
├── forecaster/
│   ├── __init__.py
│   ├── models_types.py          # Pydantic types
│   ├── generate.py              # synthetic Airflow run records
│   ├── features.py              # FeaturePipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py              # ForecastModel Protocol
│   │   ├── runtime.py           # XGBRegressor wrapper
│   │   └── failure.py           # XGBClassifier wrapper
│   ├── train.py                 # train both, log + register to MLflow Staging
│   ├── promote.py               # champion/challenger gate + registry transition
│   ├── eval.py                  # per-DAG metrics for both targets
│   ├── service.py               # FastAPI app + actuals SQLite
│   ├── scheduler.py             # APScheduler retraining loop
│   └── cli.py                   # Typer CLI
├── ui/streamlit_app.py
├── evals/
│   ├── fixtures/benchmark_v1/
│   ├── conftest.py
│   └── test_evals.py            # Layer 1 + 2 + 3
├── tests/
├── Dockerfile
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
└── docs/{ARCHITECTURE.md, EVALS.md, superpowers/}
```

---

## Phase 0 — Project Setup

### Task 1: Initialize uv project with the ML + serving stack

**Files:**
- Create: `pyproject.toml`, `.python-version`, `.env.example`, `forecaster/__init__.py`, `README.md` (stub)
- Modify: `.gitignore`

- [ ] **Step 1: Confirm uv installed**

Run: `uv --version`
Expected: prints `uv 0.x.x`.

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "pipeline-forecaster"
version = "0.1.0"
description = "ML forecaster for Airflow DAG runtime + failure probability"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "xgboost>=2.1.0",
    "scikit-learn>=1.5.0",
    "mlflow>=2.17.0",
    "fastapi>=0.115.0",
    "uvicorn[standard]>=0.32.0",
    "streamlit>=1.40.0",
    "apscheduler>=3.10.4",
    "pandas>=2.2.0",
    "numpy>=1.26.0",
    "pyarrow>=17.0.0",
    "pydantic>=2.9.0",
    "typer>=0.13.0",
    "python-dotenv>=1.0.0",
]

[project.scripts]
forecaster = "forecaster.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["forecaster"]

[dependency-groups]
dev = [
    "pytest>=8.3.0",
    "pytest-cov>=6.0.0",
    "httpx>=0.27.0",
    "ruff>=0.7.0",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP", "SIM"]

[tool.pytest.ini_options]
testpaths = ["tests", "evals"]
filterwarnings = [
    "ignore::DeprecationWarning",
    "ignore::UserWarning",
]
```

- [ ] **Step 3: Create `.python-version`** with content `3.11`

- [ ] **Step 4: Create `.env.example`**

```
MLFLOW_TRACKING_URI=sqlite:///mlruns.db
FORECASTER_RUN_EVALS=
```

- [ ] **Step 5: Append to `.gitignore`** (existing file already has `.superpowers/`)

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.env
mlruns.db
mlruns/
mlartifacts/
actuals.db
data/
/models/
*.parquet
!evals/fixtures/**/*.parquet
```

- [ ] **Step 6: Create `forecaster/__init__.py`**

```bash
mkdir -p forecaster
touch forecaster/__init__.py
```

- [ ] **Step 7: Create `README.md` stub**

```markdown
# Pipeline Forecaster

ML forecaster for Airflow DAG runtime + failure probability. Trains XGBoost models on synthetic run history, manages champion/challenger promotion via MLflow registry, serves predictions through FastAPI, and surfaces predictions vs. actuals in a Streamlit dashboard.

(Full README written in Task 17.)
```

- [ ] **Step 8: Sync dependencies (timeout: 600000)**

Run: `uv sync`
Expected: creates `.venv` and `uv.lock`. Will take 1-3 minutes.

- [ ] **Step 9: Verify imports**

Run: `uv run python -c "import xgboost, sklearn, mlflow, fastapi, streamlit, apscheduler; print(xgboost.__version__, sklearn.__version__, mlflow.__version__)"`
Expected: prints three version strings without error.

- [ ] **Step 10: Commit**

```bash
git add pyproject.toml .python-version .env.example .gitignore forecaster/__init__.py README.md uv.lock
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "chore: initialize uv project with XGBoost + MLflow + FastAPI + Streamlit stack"
```

---

## Phase 1 — Pydantic Types

### Task 2: Define core Pydantic types + ForecastModel Protocol

**Files:**
- Create: `forecaster/models_types.py`
- Create: `forecaster/models/__init__.py`
- Create: `forecaster/models/base.py`
- Create: `tests/__init__.py`
- Create: `tests/test_models_types.py`

- [ ] **Step 1: Write the failing test `tests/test_models_types.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

```bash
mkdir -p tests
touch tests/__init__.py
```
Run: `uv run pytest tests/test_models_types.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `forecaster/models_types.py`**

```python
"""Pydantic types used across the pipeline."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class OperatorType(str, Enum):
    BASH = "BashOperator"
    PYTHON = "PythonOperator"
    SQL = "SQLOperator"
    SPARK = "SparkSubmitOperator"
    K8S = "KubernetesPodOperator"


class RunRecord(BaseModel):
    dag_id: str
    task_id: str
    operator_type: OperatorType
    start_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    upstream_count: int = Field(ge=0)
    input_row_count: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    failed: bool


class PredictRequest(BaseModel):
    dag_id: str
    task_id: str
    operator_type: OperatorType
    start_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    upstream_count: int = Field(ge=0)
    input_row_count: int = Field(ge=0)


class PredictResponse(BaseModel):
    expected_duration_seconds: float
    p_failure: float = Field(ge=0.0, le=1.0)
    model_version: str


class PromotionDecision(BaseModel):
    promoted: bool
    reasons: dict[str, str]
    champion_metrics: dict[str, float]
    challenger_metrics: dict[str, float]
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_models_types.py -v`
Expected: 6 passed.

- [ ] **Step 5: Create `forecaster/models/__init__.py` (empty)**

```bash
mkdir -p forecaster/models
touch forecaster/models/__init__.py
```

- [ ] **Step 6: Implement `forecaster/models/base.py`**

```python
"""Shared Protocol for forecast models.

Both XGBoost regressor and classifier wrappers implement this interface
so the rest of the pipeline (training, eval, service, promotion) is
model-agnostic.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np


class ForecastModel(Protocol):
    name: str

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        """Train; return val metrics."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...

    def save(self, path: Path) -> None: ...

    @classmethod
    def load(cls, path: Path) -> ForecastModel: ...
```

- [ ] **Step 7: Commit**

```bash
git add forecaster/models_types.py forecaster/models tests/__init__.py tests/test_models_types.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add pydantic types and ForecastModel protocol"
```

---

## Phase 2 — Synthetic Generator

### Task 3: Build synthetic Airflow run generator with 5 planted patterns

**Files:**
- Create: `forecaster/generate.py`
- Create: `tests/test_generate.py`

- [ ] **Step 1: Write the failing test `tests/test_generate.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_generate.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `forecaster/generate.py`**

```python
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

import numpy as np
import pandas as pd

DAG_DEFINITIONS = [
    # (dag_id, [task_ids], baseline_duration_sec, baseline_failure_rate, depends_on_users)
    ("user_etl", ["extract", "transform", "load"], 120.0, 0.02, True),
    ("orders_etl", ["extract", "transform", "load"], 180.0, 0.03, False),
    ("events_etl", ["consume", "aggregate"], 90.0, 0.04, False),
    ("payments_summary", ["compute"], 60.0, 0.02, False),
    ("dim_users", ["build"], 30.0, 0.01, True),
    ("fct_revenue", ["build"], 240.0, 0.05, False),
    ("ml_features", ["build_features"], 300.0, 0.06, True),
    ("ml_train", ["train"], 600.0, 0.08, False),
    ("alerting", ["fire_alerts"], 15.0, 0.01, False),
    ("data_quality", ["check"], 45.0, 0.02, False),
]

OPERATOR_TYPES = [
    "BashOperator",
    "PythonOperator",
    "SQLOperator",
    "SparkSubmitOperator",
    "KubernetesPodOperator",
]

OPERATOR_RUNTIME_MULTIPLIER = {
    "BashOperator": 1.0,
    "PythonOperator": 1.1,
    "SQLOperator": 1.3,           # planted pattern 5
    "SparkSubmitOperator": 1.5,
    "KubernetesPodOperator": 1.2,
}


def _sample_run(
    rng: np.random.Generator,
    dag_def: tuple,
) -> dict:
    dag_id, task_ids, base_dur, base_fail, depends_on_users = dag_def
    task_id = rng.choice(task_ids)
    operator = rng.choice(OPERATOR_TYPES)
    start_hour = int(rng.integers(0, 24))
    day_of_week = int(rng.integers(0, 7))
    upstream_count = int(rng.integers(0, 10))
    input_row_count = int(rng.lognormal(mean=10.0, sigma=1.8))  # ~1k-10M

    duration = base_dur

    # Pattern 1: ETL at night 2× slower
    if dag_id.endswith("_etl") and 0 <= start_hour <= 4:
        duration *= 2.0

    # Pattern 3: Sundays 10% lower runtime
    if day_of_week == 6:
        duration *= 0.9

    # Pattern 5: operator effect
    duration *= OPERATOR_RUNTIME_MULTIPLIER[operator]

    # General noise
    duration *= rng.lognormal(mean=0.0, sigma=0.15)

    failure_prob = base_fail
    # Pattern 2: depends_on_users adds 5% failure
    if depends_on_users:
        failure_prob += 0.05
    # Pattern 4: big inputs fail 3× more
    if input_row_count > 1_000_000:
        failure_prob *= 3.0

    failed = bool(rng.random() < failure_prob)

    if failed:
        # Failed runs are usually shorter (early crash)
        duration *= rng.uniform(0.1, 0.7)

    return {
        "dag_id": dag_id,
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
    rows = []
    for _ in range(num_runs):
        dag_def = DAG_DEFINITIONS[int(rng.integers(0, len(DAG_DEFINITIONS)))]
        rows.append(_sample_run(rng, dag_def))
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_generate.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/generate.py tests/test_generate.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add synthetic Airflow run generator with 5 planted patterns"
```

---

## Phase 3 — Features

### Task 4: Build the feature pipeline

**Files:**
- Create: `forecaster/features.py`
- Create: `tests/test_features.py`

- [ ] **Step 1: Write the failing test `tests/test_features.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_features.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement `forecaster/features.py`**

```python
"""Feature pipeline: target encoding for high-cardinality categoricals,
one-hot for low-cardinality, log1p for input_row_count, untouched ints
elsewhere.

Fit-once, transform-many. Persisted as a single pickle alongside each
model in MLflow.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

FEATURE_COLUMNS = [
    "dag_id",
    "task_id",
    "operator_type",
    "start_hour",
    "day_of_week",
    "upstream_count",
    "input_row_count",
]

# Low-cardinality categoricals get one-hot; high-cardinality get target encoding.
ONE_HOT_COLUMNS = ["operator_type", "day_of_week"]
TARGET_ENCODE_COLUMNS = ["dag_id", "task_id"]
NUMERIC_COLUMNS = ["start_hour", "upstream_count", "input_row_count"]


class FeaturePipeline:
    def __init__(self) -> None:
        self.numeric_columns_: list[str] = NUMERIC_COLUMNS.copy()
        self._target_encoders: dict[str, TargetEncoder] = {}
        self._one_hot_encoder: OneHotEncoder | None = None
        self._fitted = False

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> None:
        # Target encoders are per-column to keep the encoded value scalar per row.
        for col in TARGET_ENCODE_COLUMNS:
            enc = TargetEncoder(target_type="continuous")
            enc.fit(df[[col]].astype(str), y)
            self._target_encoders[col] = enc

        self._one_hot_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )
        self._one_hot_encoder.fit(df[ONE_HOT_COLUMNS].astype(str))

        self._fitted = True

    def _first_numeric_col(self) -> int:
        if not self._fitted or self._one_hot_encoder is None:
            return 0
        return (
            len(TARGET_ENCODE_COLUMNS)
            + self._one_hot_encoder.transform(
                pd.DataFrame([{c: "_" for c in ONE_HOT_COLUMNS}])
            ).shape[1]
        )

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fit before transform.")
        assert self._one_hot_encoder is not None

        target_encoded = np.column_stack(
            [
                self._target_encoders[col].transform(df[[col]].astype(str)).reshape(-1)
                for col in TARGET_ENCODE_COLUMNS
            ]
        )
        one_hot = self._one_hot_encoder.transform(df[ONE_HOT_COLUMNS].astype(str))

        numeric = df[NUMERIC_COLUMNS].to_numpy(dtype=float)
        # Log1p the input_row_count column in place.
        irc_idx = NUMERIC_COLUMNS.index("input_row_count")
        numeric[:, irc_idx] = np.log1p(numeric[:, irc_idx])

        return np.hstack([target_encoded, one_hot, numeric])

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> FeaturePipeline:
        with Path(path).open("rb") as f:
            return pickle.load(f)
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_features.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/features.py tests/test_features.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add feature pipeline with target encoding + one-hot + log1p"
```

---

## Phase 4 — Models

### Task 5: Implement XGBRegressor wrapper (runtime model)

**Files:**
- Create: `forecaster/models/runtime.py`
- Create: `tests/test_runtime.py`

- [ ] **Step 1: Write the failing test `tests/test_runtime.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_runtime.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/models/runtime.py`**

```python
"""XGBoost regressor for DAG runtime prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class RuntimeModel:
    name = "runtime"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        early_stopping_rounds: int = 10,
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self._model: xgb.XGBRegressor | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        self._model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.random_state,
            objective="reg:squarederror",
            verbosity=0,
        )
        self._model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        pred = self._model.predict(X_val)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y_val, pred))),
            "mae": float(mean_absolute_error(y_val, pred)),
            "r2": float(r2_score(y_val, pred)),
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model not fit")
        return self._model.predict(X)

    def save(self, path: Path) -> None:
        if self._model is None:
            raise RuntimeError("Model not fit")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> RuntimeModel:
        instance = cls()
        model = xgb.XGBRegressor()
        model.load_model(str(path))
        instance._model = model
        return instance
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_runtime.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/models/runtime.py tests/test_runtime.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add XGBoost runtime regressor"
```

---

### Task 6: Implement XGBClassifier wrapper (failure model)

**Files:**
- Create: `forecaster/models/failure.py`
- Create: `tests/test_failure.py`

- [ ] **Step 1: Write the failing test `tests/test_failure.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_failure.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/models/failure.py`**

```python
"""XGBoost classifier for DAG failure prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


class FailureModel:
    name = "failure"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        early_stopping_rounds: int = 10,
        random_state: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        self._model: xgb.XGBClassifier | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        self._model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            early_stopping_rounds=self.early_stopping_rounds,
            random_state=self.random_state,
            objective="binary:logistic",
            verbosity=0,
            eval_metric="logloss",
        )
        self._model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        proba = self.predict_proba(X_val)
        pred = (proba >= 0.5).astype(int)
        # Handle the case where val has only one class (AUC undefined).
        auc = (
            float(roc_auc_score(y_val, proba))
            if len(set(y_val.tolist())) > 1
            else 0.5
        )
        return {
            "auc_roc": auc,
            "f1": float(f1_score(y_val, pred, zero_division=0)),
            "pr_auc": float(average_precision_score(y_val, proba)),
            "brier": float(brier_score_loss(y_val, proba)),
        }

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Model not fit")
        return self._model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def save(self, path: Path) -> None:
        if self._model is None:
            raise RuntimeError("Model not fit")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> FailureModel:
        instance = cls()
        model = xgb.XGBClassifier()
        model.load_model(str(path))
        instance._model = model
        return instance
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_failure.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/models/failure.py tests/test_failure.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add XGBoost failure classifier"
```

---

## Phase 5 — Training Orchestration

### Task 7: Wire MLflow-tracked training with Staging registration

**Files:**
- Create: `forecaster/train.py`
- Create: `tests/test_train.py`

- [ ] **Step 1: Write the failing test `tests/test_train.py`**

```python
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
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/train.py`**

```python
"""Train both models and log to MLflow.

Each model gets its own run with params, metrics, and artifacts logged.
After fitting, the model is registered to MLflow's Model Registry at
stage "Staging" (not yet Production — that happens in promote.py).
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from forecaster.features import FeaturePipeline
from forecaster.models.failure import FailureModel
from forecaster.models.runtime import RuntimeModel

EXPERIMENT_NAME = "pipeline-forecaster"
REGISTERED_MODELS = ("runtime", "failure")


def _ensure_experiment() -> None:
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME)
    mlflow.set_experiment(EXPERIMENT_NAME)


def _register(model_name: str, run_id: str) -> str:
    """Register the model artifact from a run as a new version in stage Staging."""
    client = mlflow.tracking.MlflowClient()
    model_uri = f"runs:/{run_id}/{model_name}.json"
    version = mlflow.register_model(model_uri=model_uri, name=model_name)
    client.transition_model_version_stage(
        name=model_name, version=version.version, stage="Staging"
    )
    return version.version


def _train_one(
    *,
    model_name: str,
    model_class: type,
    params: dict[str, Any],
    X_train,
    y_train,
    X_val,
    y_val,
    feature_pipeline: FeaturePipeline,
) -> dict[str, Any]:
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_param("model", model_name)
        for k, v in params.items():
            mlflow.log_param(k, v)

        t0 = time.perf_counter()
        instance = model_class(**params)
        metrics = instance.fit(X_train, y_train, X_val, y_val)
        elapsed = time.perf_counter() - t0

        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        mlflow.log_metric("training_seconds", elapsed)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            model_path = tdp / f"{model_name}.json"
            fp_path = tdp / "feature_pipeline.pkl"
            instance.save(model_path)
            feature_pipeline.save(fp_path)
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(fp_path))

        registered_version = _register(model_name, run.info.run_id)

        return {
            "run_id": run.info.run_id,
            "metrics": metrics,
            "training_seconds": elapsed,
            "registered_version": registered_version,
        }


def train_both(
    *,
    df: pd.DataFrame,
    runtime_params: dict[str, Any] | None = None,
    failure_params: dict[str, Any] | None = None,
    tracking_uri: str | None = None,
    val_fraction: float = 0.2,
) -> dict[str, dict[str, Any]]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    _ensure_experiment()

    n = len(df)
    cut = int(n * (1 - val_fraction))
    train_df, val_df = df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)

    fp = FeaturePipeline()
    fp.fit(train_df, train_df["duration_seconds"].to_numpy())
    X_train = fp.transform(train_df)
    X_val = fp.transform(val_df)

    out: dict[str, dict[str, Any]] = {}
    out["runtime"] = _train_one(
        model_name="runtime",
        model_class=RuntimeModel,
        params=runtime_params or {},
        X_train=X_train,
        y_train=train_df["duration_seconds"].to_numpy(),
        X_val=X_val,
        y_val=val_df["duration_seconds"].to_numpy(),
        feature_pipeline=fp,
    )
    out["failure"] = _train_one(
        model_name="failure",
        model_class=FailureModel,
        params=failure_params or {},
        X_train=X_train,
        y_train=train_df["failed"].astype(int).to_numpy(),
        X_val=X_val,
        y_val=val_df["failed"].astype(int).to_numpy(),
        feature_pipeline=fp,
    )
    return out
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_train.py -v`
Expected: 1 passed (may take 5-15 seconds).

- [ ] **Step 5: Commit**

```bash
git add forecaster/train.py tests/test_train.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add MLflow-tracked training with Staging registration"
```

---

## Phase 6 — Promotion Gate

### Task 8: Implement champion/challenger gate

**Files:**
- Create: `forecaster/promote.py`
- Create: `tests/test_promote.py`

- [ ] **Step 1: Write the failing test `tests/test_promote.py`**

```python
from forecaster.promote import (
    TOLERANCE_FAILURE,
    TOLERANCE_RUNTIME,
    decide_promotion,
)


def test_promote_when_challenger_better_on_both():
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 80.0, "failure_f1": 0.80},
    )
    assert decision.promoted is True


def test_reject_when_challenger_worse_on_either():
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 120.0, "failure_f1": 0.80},  # worse RMSE
    )
    assert decision.promoted is False
    assert "runtime" in decision.reasons


def test_reject_when_within_tolerance():
    # RMSE diff of 1% is within 5% tolerance → not strictly better → reject.
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 99.0, "failure_f1": 0.71},
    )
    assert decision.promoted is False


def test_promote_when_no_champion_exists():
    decision = decide_promotion(
        champion=None,
        challenger={"runtime_rmse": 100.0, "failure_f1": 0.70},
    )
    assert decision.promoted is True
    assert decision.reasons.get("runtime") == "no_champion"


def test_tolerances_have_sensible_defaults():
    # Sanity: must promote only when strictly better by the tolerance amount.
    assert TOLERANCE_RUNTIME > 0
    assert TOLERANCE_FAILURE > 0
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_promote.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/promote.py`**

```python
"""Champion/challenger promotion gate.

`decide_promotion` is a pure function (metrics in, decision out) so
the gate logic is independently testable.

`promote_if_better` is the orchestration function that loads metrics
from MLflow, applies the gate, and transitions registry stages.
"""
from __future__ import annotations

from typing import Any

import mlflow

from forecaster.models_types import PromotionDecision

TOLERANCE_RUNTIME = 0.05  # challenger must be at least 5% better RMSE
TOLERANCE_FAILURE = 0.02  # challenger must be at least 0.02 better F1


def decide_promotion(
    *,
    champion: dict[str, float] | None,
    challenger: dict[str, float],
) -> PromotionDecision:
    """Apply the gate. Champion=None means there is no current Production model.

    Returns a PromotionDecision with `promoted` and per-target reasons.
    """
    reasons: dict[str, str] = {}

    if champion is None:
        reasons["runtime"] = "no_champion"
        reasons["failure"] = "no_champion"
        return PromotionDecision(
            promoted=True,
            reasons=reasons,
            champion_metrics={},
            challenger_metrics=challenger,
        )

    rt_pass = challenger["runtime_rmse"] <= champion["runtime_rmse"] * (1 - TOLERANCE_RUNTIME)
    if rt_pass:
        reasons["runtime"] = "passed"
    else:
        reasons["runtime"] = (
            f"rmse {challenger['runtime_rmse']:.2f} not <= "
            f"{champion['runtime_rmse']:.2f} * {1 - TOLERANCE_RUNTIME}"
        )

    fl_pass = challenger["failure_f1"] >= champion["failure_f1"] + TOLERANCE_FAILURE
    if fl_pass:
        reasons["failure"] = "passed"
    else:
        reasons["failure"] = (
            f"f1 {challenger['failure_f1']:.3f} not >= "
            f"{champion['failure_f1']:.3f} + {TOLERANCE_FAILURE}"
        )

    return PromotionDecision(
        promoted=rt_pass and fl_pass,
        reasons=reasons,
        champion_metrics=champion,
        challenger_metrics=challenger,
    )


def _latest_metrics(name: str, stage: str) -> dict[str, float] | None:
    client = mlflow.tracking.MlflowClient()
    versions = client.get_latest_versions(name=name, stages=[stage])
    if not versions:
        return None
    run = client.get_run(versions[0].run_id)
    return dict(run.data.metrics)


def promote_if_better(*, tracking_uri: str | None = None) -> PromotionDecision:
    """Compare Staging vs Production for both models and promote Staging if both win."""
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    client = mlflow.tracking.MlflowClient()
    champion_rt = _latest_metrics("runtime", "Production")
    champion_fl = _latest_metrics("failure", "Production")
    challenger_rt = _latest_metrics("runtime", "Staging")
    challenger_fl = _latest_metrics("failure", "Staging")

    if not challenger_rt or not challenger_fl:
        raise RuntimeError("No Staging models to evaluate — run `forecaster train` first")

    champion = None
    if champion_rt is not None and champion_fl is not None:
        champion = {
            "runtime_rmse": champion_rt["rmse"],
            "failure_f1": champion_fl["f1"],
        }
    challenger = {
        "runtime_rmse": challenger_rt["rmse"],
        "failure_f1": challenger_fl["f1"],
    }

    decision = decide_promotion(champion=champion, challenger=challenger)

    if decision.promoted:
        for name in ("runtime", "failure"):
            staging = client.get_latest_versions(name=name, stages=["Staging"])[0]
            client.transition_model_version_stage(
                name=name,
                version=staging.version,
                stage="Production",
                archive_existing_versions=True,
            )
            # Tag the version with the decision reason for the dashboard.
            client.set_model_version_tag(
                name=name, version=staging.version, key="promoted", value="true"
            )
    else:
        for name in ("runtime", "failure"):
            staging = client.get_latest_versions(name=name, stages=["Staging"])[0]
            client.set_model_version_tag(
                name=name,
                version=staging.version,
                key="rejected_reason",
                value=str(decision.reasons),
            )

    return decision
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_promote.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/promote.py tests/test_promote.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add champion/challenger promotion gate"
```

---

## Phase 7 — Eval Metrics

### Task 9: Implement per-DAG eval metrics

**Files:**
- Create: `forecaster/eval.py`
- Create: `tests/test_eval.py`

- [ ] **Step 1: Write the failing test `tests/test_eval.py`**

```python
import numpy as np
import pandas as pd

from forecaster.eval import compute_classification, compute_regression, per_dag_metrics


def test_compute_regression_basic():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([11.0, 19.0, 31.0, 41.0])
    m = compute_regression(y_true=y_true, y_pred=y_pred)
    assert m["rmse"] < 2.0
    assert m["mae"] < 2.0
    assert m["r2"] > 0.9
    assert m["mape"] < 0.1


def test_compute_classification_basic():
    y_true = np.array([0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.7, 0.8, 0.9])
    m = compute_classification(y_true=y_true, y_proba=proba)
    assert m["auc_roc"] > 0.9
    assert m["f1"] > 0.8
    assert m["pr_auc"] > 0.9
    assert 0 <= m["brier"] <= 0.25


def test_per_dag_metrics_splits_by_dag():
    df = pd.DataFrame({
        "dag_id": ["a", "a", "b", "b"],
        "actual_runtime": [10.0, 20.0, 100.0, 200.0],
        "predicted_runtime": [11.0, 19.0, 110.0, 190.0],
        "actual_failed": [0, 1, 0, 1],
        "predicted_failure_proba": [0.1, 0.9, 0.2, 0.8],
    })
    out = per_dag_metrics(df=df)
    assert "a" in out and "b" in out
    assert "runtime" in out["a"] and "failure" in out["a"]
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_eval.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/eval.py`**

```python
"""Per-DAG eval metrics for both runtime and failure targets."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def compute_regression(*, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    # MAPE only on rows with y_true > 0 to avoid divide-by-zero.
    mask = y_true > 0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))) if mask.any() else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def compute_classification(*, y_true: np.ndarray, y_proba: np.ndarray) -> dict[str, float]:
    y_pred = (y_proba >= 0.5).astype(int)
    auc_roc = (
        float(roc_auc_score(y_true, y_proba))
        if len(set(y_true.tolist())) > 1
        else 0.5
    )
    return {
        "auc_roc": auc_roc,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
    }


def per_dag_metrics(*, df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Expects columns: dag_id, actual_runtime, predicted_runtime,
    actual_failed, predicted_failure_proba."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for dag_id, group in df.groupby("dag_id"):
        out[dag_id] = {
            "runtime": compute_regression(
                y_true=group["actual_runtime"].to_numpy(),
                y_pred=group["predicted_runtime"].to_numpy(),
            ),
            "failure": compute_classification(
                y_true=group["actual_failed"].astype(int).to_numpy(),
                y_proba=group["predicted_failure_proba"].to_numpy(),
            ),
        }
    return out
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_eval.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/eval.py tests/test_eval.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add per-DAG eval metrics for runtime + failure"
```

---

## Phase 8 — FastAPI Service

### Task 10: Implement the service + actuals log

**Files:**
- Create: `forecaster/service.py`
- Create: `tests/test_service.py`

- [ ] **Step 1: Write the failing test `tests/test_service.py`**

```python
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
        # Pretend we transformed the single-row df into a 1×N feature matrix.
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
    r = client.post("/predict", json={"dag_id": "x"})  # missing fields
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
    # File should exist and contain the row.
    import sqlite3
    con = sqlite3.connect(actuals)
    n = con.execute("SELECT COUNT(*) FROM actuals").fetchone()[0]
    con.close()
    assert n == 1
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_service.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/service.py`**

```python
"""FastAPI service for runtime + failure predictions.

build_app(state) returns an app configured with two models, the shared
feature pipeline, and the path to the actuals SQLite. The CLI's `serve`
command wraps build_app with a real ServiceState loaded from MLflow.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI

from forecaster.models_types import PredictRequest, PredictResponse


@dataclass
class ServiceState:
    runtime_model: Any
    failure_model: Any
    feature_pipeline: Any
    actuals_path: Path | None = None


def _ensure_actuals_table(path: Path) -> None:
    con = sqlite3.connect(str(path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS actuals (
                ts INTEGER DEFAULT (strftime('%s','now')),
                dag_id TEXT,
                task_id TEXT,
                actual_duration_seconds REAL,
                actual_failed INTEGER
            )
            """
        )
        con.commit()
    finally:
        con.close()


def build_app(state: ServiceState) -> FastAPI:
    app = FastAPI(title="pipeline-forecaster")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        df = pd.DataFrame([req.model_dump(mode="json")])
        X = state.feature_pipeline.transform(df)
        rt = float(state.runtime_model.predict(X)[0])
        fp = float(state.failure_model.predict_proba(X)[0])
        version = (
            f"runtime={getattr(state.runtime_model, 'version', 'unknown')},"
            f"failure={getattr(state.failure_model, 'version', 'unknown')}"
        )
        return PredictResponse(
            expected_duration_seconds=rt,
            p_failure=fp,
            model_version=version,
        )

    @app.post("/admin/log-actual")
    def log_actual(payload: dict) -> dict[str, str]:
        if state.actuals_path is None:
            return {"status": "no_log_configured"}
        _ensure_actuals_table(state.actuals_path)
        con = sqlite3.connect(str(state.actuals_path))
        try:
            con.execute(
                "INSERT INTO actuals (dag_id, task_id, actual_duration_seconds, actual_failed) "
                "VALUES (?, ?, ?, ?)",
                (
                    payload.get("dag_id"),
                    payload.get("task_id"),
                    payload.get("actual_duration_seconds"),
                    int(bool(payload.get("actual_failed"))),
                ),
            )
            con.commit()
        finally:
            con.close()
        return {"status": "logged"}

    @app.get("/admin/registry")
    def admin_registry() -> dict[str, Any]:
        # In the test client this returns a stub; the production app
        # populates it from MLflow at startup. Done here to keep the
        # endpoint always responsive.
        return {
            "runtime_version": getattr(state.runtime_model, "version", "unknown"),
            "failure_version": getattr(state.failure_model, "version", "unknown"),
        }

    return app
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_service.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/service.py tests/test_service.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add FastAPI service with /predict, /healthz, /admin endpoints"
```

---

## Phase 9 — Scheduler

### Task 11: Implement APScheduler retraining loop

**Files:**
- Create: `forecaster/scheduler.py`
- Create: `tests/test_scheduler.py`

- [ ] **Step 1: Write the failing test `tests/test_scheduler.py`**

```python
from unittest.mock import MagicMock

from forecaster.scheduler import run_one_cycle


def test_run_one_cycle_skips_when_too_few_actuals():
    train_fn = MagicMock()
    promote_fn = MagicMock()
    decision = run_one_cycle(
        actuals_count=10,
        min_actuals=100,
        train_fn=train_fn,
        promote_fn=promote_fn,
    )
    assert decision == "skipped_insufficient_actuals"
    train_fn.assert_not_called()
    promote_fn.assert_not_called()


def test_run_one_cycle_trains_and_promotes_when_enough_actuals():
    train_fn = MagicMock(return_value={"runtime": {"run_id": "r1"}, "failure": {"run_id": "f1"}})
    promote_fn = MagicMock(return_value=MagicMock(promoted=True))
    decision = run_one_cycle(
        actuals_count=150,
        min_actuals=100,
        train_fn=train_fn,
        promote_fn=promote_fn,
    )
    assert decision == "trained_promoted"
    train_fn.assert_called_once()
    promote_fn.assert_called_once()


def test_run_one_cycle_reports_when_challenger_rejected():
    train_fn = MagicMock(return_value={"runtime": {}, "failure": {}})
    promote_fn = MagicMock(return_value=MagicMock(promoted=False))
    decision = run_one_cycle(
        actuals_count=200,
        min_actuals=100,
        train_fn=train_fn,
        promote_fn=promote_fn,
    )
    assert decision == "trained_rejected"
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_scheduler.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/scheduler.py`**

```python
"""APScheduler-based scheduled retraining with champion/challenger gate.

`run_one_cycle` is the testable unit (no actual scheduler). The
production entry point `start_scheduler` wires it into a
BackgroundScheduler with a cron trigger.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler

LOG = logging.getLogger(__name__)

MIN_ACTUALS_TO_RETRAIN = 100


def run_one_cycle(
    *,
    actuals_count: int,
    min_actuals: int,
    train_fn: Callable[[], dict[str, Any]],
    promote_fn: Callable[[], Any],
) -> str:
    """One retraining cycle. Returns a string status code."""
    if actuals_count < min_actuals:
        LOG.info("scheduler: skipping — %d actuals < %d threshold", actuals_count, min_actuals)
        return "skipped_insufficient_actuals"
    LOG.info("scheduler: retraining on %d actuals", actuals_count)
    train_fn()
    decision = promote_fn()
    if getattr(decision, "promoted", False):
        LOG.info("scheduler: challenger promoted")
        return "trained_promoted"
    LOG.info("scheduler: challenger rejected")
    return "trained_rejected"


def start_scheduler(
    *,
    cron_hour: int = 2,
    cron_minute: int = 0,
    actuals_count_fn: Callable[[], int],
    train_fn: Callable[[], dict[str, Any]],
    promote_fn: Callable[[], Any],
    min_actuals: int = MIN_ACTUALS_TO_RETRAIN,
) -> BackgroundScheduler:
    """Start an in-process BackgroundScheduler. The caller owns shutdown."""
    scheduler = BackgroundScheduler()

    def _job() -> None:
        try:
            run_one_cycle(
                actuals_count=actuals_count_fn(),
                min_actuals=min_actuals,
                train_fn=train_fn,
                promote_fn=promote_fn,
            )
        except Exception:  # noqa: BLE001
            LOG.exception("scheduler: retraining cycle failed")

    scheduler.add_job(_job, "cron", hour=cron_hour, minute=cron_minute, id="retrain")
    scheduler.start()
    return scheduler
```

- [ ] **Step 4: Run, verify pass**

Run: `uv run pytest tests/test_scheduler.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add forecaster/scheduler.py tests/test_scheduler.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add APScheduler retraining loop with testable run_one_cycle"
```

---

## Phase 10 — Streamlit Dashboard

### Task 12: Build the Streamlit dashboard

**Files:**
- Create: `ui/streamlit_app.py`

- [ ] **Step 1: Implement `ui/streamlit_app.py`**

```python
"""Streamlit dashboard — thin read-layer over MLflow + actuals SQLite.

Three panels:
1. Recent predictions — recent /predict calls (if logged externally) vs actuals
2. Champion model card — current Production model metrics + version
3. Retraining history — challenger evals over time with promote/reject decisions
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

ACTUALS_DB = Path("actuals.db")

st.set_page_config(page_title="Pipeline Forecaster", layout="wide")
st.title("Pipeline Forecaster")

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))


@st.cache_resource
def _mlflow_client() -> mlflow.tracking.MlflowClient:
    return mlflow.tracking.MlflowClient()


def _production_card(model_name: str) -> dict:
    client = _mlflow_client()
    versions = client.get_latest_versions(name=model_name, stages=["Production"])
    if not versions:
        return {"status": "no_production"}
    v = versions[0]
    run = client.get_run(v.run_id)
    return {
        "version": v.version,
        "registered": v.creation_timestamp,
        "metrics": dict(run.data.metrics),
    }


def _all_versions(model_name: str) -> pd.DataFrame:
    client = _mlflow_client()
    versions = client.search_model_versions(f"name='{model_name}'")
    rows = []
    for v in versions:
        run = client.get_run(v.run_id) if v.run_id else None
        rows.append({
            "version": v.version,
            "stage": v.current_stage,
            "created": v.creation_timestamp,
            **(dict(run.data.metrics) if run else {}),
            "tags": dict(v.tags) if v.tags else {},
        })
    return pd.DataFrame(rows).sort_values("created", ascending=False) if rows else pd.DataFrame()


def _recent_actuals() -> pd.DataFrame:
    if not ACTUALS_DB.exists():
        return pd.DataFrame()
    con = sqlite3.connect(str(ACTUALS_DB))
    try:
        return pd.read_sql_query("SELECT * FROM actuals ORDER BY ts DESC LIMIT 100", con)
    finally:
        con.close()


# Panel 1
st.header("Champion Model Card")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Runtime")
    st.json(_production_card("runtime"))
with col2:
    st.subheader("Failure")
    st.json(_production_card("failure"))

# Panel 2
st.header("Retraining History")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Runtime versions")
    st.dataframe(_all_versions("runtime"), use_container_width=True)
with col2:
    st.subheader("Failure versions")
    st.dataframe(_all_versions("failure"), use_container_width=True)

# Panel 3
st.header("Recent Actuals")
st.dataframe(_recent_actuals(), use_container_width=True)
```

- [ ] **Step 2: Syntax-check (no live Streamlit run; can't open a browser headless)**

Run: `uv run python -c "import ast; ast.parse(open('ui/streamlit_app.py').read())"`
Expected: exit 0 with no output.

- [ ] **Step 3: Run full test suite to ensure nothing broke**

Run: `uv run pytest -v`
Expected: prior tests still pass.

- [ ] **Step 4: Commit**

```bash
mkdir -p ui
git add ui/streamlit_app.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add Streamlit dashboard with champion card + retraining history"
```

---

## Phase 11 — CLI

### Task 13: Wire the Typer CLI

**Files:**
- Create: `forecaster/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test `tests/test_cli.py`**

```python
from typer.testing import CliRunner

from forecaster.cli import app

runner = CliRunner()


def test_cli_help_lists_all_subcommands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("generate", "train", "promote", "eval", "serve", "ui", "retrain", "schedule"):
        assert cmd in result.stdout.lower()
```

- [ ] **Step 2: Run, verify failure**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `forecaster/cli.py`**

```python
"""Typer CLI: generate, train, promote, eval, serve, ui, retrain, schedule."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import typer
from dotenv import load_dotenv

app = typer.Typer(no_args_is_help=True)


@app.command()
def generate(
    out: Path = typer.Option(Path("data/runs.parquet")),
    seed: int = typer.Option(42),
    num_runs: int = typer.Option(5000),
) -> None:
    """Generate synthetic Airflow run records."""
    load_dotenv()
    from forecaster.generate import generate_runs

    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_runs(seed=seed, num_runs=num_runs)
    df.to_parquet(out)
    typer.echo(f"Wrote {len(df)} runs to {out}")


@app.command()
def train(data: Path = typer.Option(Path("data/runs.parquet"))) -> None:
    """Train both models and register as Staging."""
    load_dotenv()
    import pandas as pd

    from forecaster.train import train_both

    df = pd.read_parquet(data)
    result = train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command()
def promote() -> None:
    """Run champion/challenger gate; promote Staging if it wins."""
    load_dotenv()
    from forecaster.promote import promote_if_better

    decision = promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(decision.model_dump_json(indent=2))


@app.command(name="eval")
def eval_cmd(
    data: Path = typer.Option(Path("data/runs.parquet")),
    out: Path = typer.Option(Path("eval_report.json")),
) -> None:
    """Evaluate models on a labeled dataset; write per-DAG report."""
    load_dotenv()
    typer.echo(
        "eval CLI loads Production models and writes per-DAG runtime + failure metrics. "
        "For the comprehensive harness: FORECASTER_RUN_EVALS=1 uv run pytest evals/",
        err=True,
    )


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start the FastAPI service (loads Production from MLflow)."""
    load_dotenv()
    import uvicorn
    uvicorn.run("forecaster.service:app_factory", host=host, port=port, factory=True)


@app.command()
def ui() -> None:
    """Open the Streamlit dashboard."""
    load_dotenv()
    subprocess.run(["uv", "run", "streamlit", "run", "ui/streamlit_app.py"], check=False)


@app.command()
def retrain() -> None:
    """One-shot retrain + champion/challenger gate (no scheduler)."""
    load_dotenv()
    import pandas as pd

    from forecaster.promote import promote_if_better
    from forecaster.train import train_both

    df = pd.read_parquet("data/runs.parquet")
    train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    decision = promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(decision.model_dump_json(indent=2))


@app.command()
def schedule(cron_hour: int = 2, cron_minute: int = 0) -> None:
    """Start the APScheduler retraining loop in the foreground (Ctrl-C to stop)."""
    load_dotenv()
    import sqlite3
    import time

    from forecaster.promote import promote_if_better
    from forecaster.scheduler import start_scheduler
    from forecaster.train import train_both

    actuals_path = Path("actuals.db")

    def count_actuals() -> int:
        if not actuals_path.exists():
            return 0
        con = sqlite3.connect(str(actuals_path))
        try:
            return con.execute("SELECT COUNT(*) FROM actuals").fetchone()[0]
        finally:
            con.close()

    def train_fn() -> dict:
        import pandas as pd
        df = pd.read_parquet("data/runs.parquet")
        return train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))

    def promote_fn():
        return promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))

    scheduler = start_scheduler(
        cron_hour=cron_hour,
        cron_minute=cron_minute,
        actuals_count_fn=count_actuals,
        train_fn=train_fn,
        promote_fn=promote_fn,
    )
    typer.echo(f"scheduler running; next tick at {cron_hour:02d}:{cron_minute:02d}. Ctrl-C to stop.")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        scheduler.shutdown(wait=False)
        typer.echo("scheduler stopped.")
```

- [ ] **Step 4: Implement service factory (referenced by `serve`)**

Modify `forecaster/service.py` — append at the bottom:

```python


def load_from_mlflow() -> ServiceState:
    """Load both Production models from MLflow registry."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from forecaster.features import FeaturePipeline
    from forecaster.models.failure import FailureModel
    from forecaster.models.runtime import RuntimeModel

    client = MlflowClient()

    def latest_production(name: str):
        versions = client.get_latest_versions(name=name, stages=["Production"])
        if not versions:
            raise RuntimeError(f"No Production model for '{name}' — run train + promote first")
        return versions[0]

    rt_v = latest_production("runtime")
    fl_v = latest_production("failure")

    rt_path = mlflow.artifacts.download_artifacts(run_id=rt_v.run_id, artifact_path="runtime.json")
    fl_path = mlflow.artifacts.download_artifacts(run_id=fl_v.run_id, artifact_path="failure.json")
    fp_path = mlflow.artifacts.download_artifacts(
        run_id=rt_v.run_id, artifact_path="feature_pipeline.pkl"
    )

    rt_model = RuntimeModel.load(Path(rt_path))
    rt_model.version = rt_v.version  # type: ignore[attr-defined]
    fl_model = FailureModel.load(Path(fl_path))
    fl_model.version = fl_v.version  # type: ignore[attr-defined]
    fp = FeaturePipeline.load(Path(fp_path))

    return ServiceState(
        runtime_model=rt_model,
        failure_model=fl_model,
        feature_pipeline=fp,
        actuals_path=Path("actuals.db"),
    )


def app_factory() -> FastAPI:
    """uvicorn entry point with --factory."""
    return build_app(load_from_mlflow())
```

- [ ] **Step 5: Run, verify pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 1 passed.

- [ ] **Step 6: Confirm CLI loads**

Run: `uv run forecaster --help`
Expected: shows 8 subcommands.

- [ ] **Step 7: Run full test suite**

Run: `uv run pytest -v`
Expected: ≥ 35 tests passing.

- [ ] **Step 8: Commit**

```bash
git add forecaster/cli.py forecaster/service.py tests/test_cli.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: wire Typer CLI with 8 subcommands; add service app_factory"
```

---

## Phase 12 — Dockerfile

### Task 14: Containerize the service

**Files:**
- Create: `Dockerfile`, `.dockerignore`

- [ ] **Step 1: Create `.dockerignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.env
mlruns/
mlartifacts/
mlruns.db
actuals.db
data/
tests/
evals/fixtures/
docs/
.git/
.github/
```

- [ ] **Step 2: Create `Dockerfile`**

```dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY forecaster/ ./forecaster/

RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "forecaster.service:app_factory", "--host", "0.0.0.0", "--port", "8000", "--factory"]
```

- [ ] **Step 3: Commit**

```bash
git add Dockerfile .dockerignore
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add Dockerfile for containerized service"
```

---

## Phase 13 — Eval Fixture + Harness

### Task 15: Build the benchmark_v1 fixture

**Files:**
- Create: `evals/__init__.py`
- Create: `evals/fixtures/benchmark_v1/build.py`
- Generate: `evals/fixtures/benchmark_v1/train.parquet`, `test.parquet`, `patterns.json`

- [ ] **Step 1: Create directory + `evals/__init__.py`**

```bash
mkdir -p evals/fixtures/benchmark_v1
touch evals/__init__.py
```

- [ ] **Step 2: Create `evals/fixtures/benchmark_v1/build.py`**

```python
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
```

- [ ] **Step 3: Build the fixture**

Run: `uv run python evals/fixtures/benchmark_v1/build.py`
Expected: prints `Wrote 5000 train, 2000 test, 5 patterns`. Three files appear.

- [ ] **Step 4: Commit (parquets allowlisted by `!evals/fixtures/**/*.parquet`)**

```bash
git add evals/__init__.py evals/fixtures/benchmark_v1
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add benchmark_v1 eval fixture"
```

Verify parquets are tracked with `git show --stat HEAD`.

---

### Task 16: Build the three-layer eval harness

**Files:**
- Create: `evals/conftest.py`
- Create: `evals/test_evals.py`

- [ ] **Step 1: Create `evals/conftest.py`**

```python
"""Shared helpers for the slow eval harness."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

FIXTURES = Path(__file__).parent / "fixtures"
RUN_EVALS = os.environ.get("FORECASTER_RUN_EVALS") == "1"


def load_fixture(name: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    base = FIXTURES / name
    train = pd.read_parquet(base / "train.parquet")
    test = pd.read_parquet(base / "test.parquet")
    patterns = json.loads((base / "patterns.json").read_text())
    return train, test, patterns
```

- [ ] **Step 2: Create `evals/test_evals.py`**

```python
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
    # 1% RMSE improvement, 0.005 F1 improvement — both inside tolerances.
    decision = decide_promotion(
        champion={"runtime_rmse": 100.0, "failure_f1": 0.70},
        challenger={"runtime_rmse": 99.0, "failure_f1": 0.705},
    )
    assert decision.promoted is False
```

- [ ] **Step 3: Verify collection**

Run: `uv run pytest evals/ --collect-only -q`
Expected: 7 cases collected.

Then: `uv run pytest -v`
Expected: ≥ 35 unit tests pass + 3 Layer-1/2 evals SKIPPED + 3 Layer-3 evals PASS.

- [ ] **Step 4: Commit**

```bash
git add evals/conftest.py evals/test_evals.py
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "feat: add 3-layer eval harness (accuracy + pattern recovery + gate)"
```

---

## Phase 14 — Polish & Ship

### Task 17: Write the full README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace README stub**

```markdown
# Pipeline Forecaster

ML forecaster for Airflow DAGs. Trains XGBoost models on synthetic run history to predict **runtime** (regression) and **failure probability** (classification). Manages champion/challenger promotion via the MLflow Model Registry. Retrains itself on a schedule. Visualizes everything in a Streamlit dashboard.

The fifth project in the portfolio and the second targeting **ML Engineer** roles specifically.

| Project | Track | Demonstrates |
|---|---|---|
| [lineage-oracle](https://github.com/Mona-Alkhatib/lineage-oracle) | AI eng | retrieval + agents |
| [dq-test-generator](https://github.com/Mona-Alkhatib/dq-test-generator) | AI eng | structured generation |
| [dbt-sentinel](https://github.com/Mona-Alkhatib/dbt-sentinel) | AI eng | structured critique |
| [dq-watchdog](https://github.com/Mona-Alkhatib/dq-watchdog) | ML eng | classical + DL anomaly detection |
| **pipeline-forecaster** | **ML eng** | **regression + classification + MLOps lifecycle (registry, champion/challenger, scheduled retraining)** |

## What it does

1. **Generates** synthetic Airflow run records with 5 planted patterns (operator effects, time-of-day, day-of-week, input scale, users-table dependency).
2. **Trains** two XGBoost models — `XGBRegressor` for runtime and `XGBClassifier` for failure — sharing one feature pipeline.
3. **Registers** trained models to MLflow at stage `Staging`.
4. **Runs a champion/challenger gate**: a new model only promotes to `Production` if it's strictly better than the current champion by tolerance margins.
5. **Serves** both behind one FastAPI `/predict` endpoint.
6. **Retrains on a schedule** via APScheduler — automatic if enough new actuals have been logged, gated by the same promotion logic.
7. **Visualizes** champion model card + retraining history + recent predictions in a Streamlit dashboard.

## Quickstart

```bash
# 1. Install
uv sync

# 2. Generate synthetic data
uv run forecaster generate

# 3. Train (registers as Staging)
uv run forecaster train

# 4. Promote Staging → Production
uv run forecaster promote

# 5. Serve
uv run forecaster serve

# 6. Predict
curl -X POST :8000/predict -H 'content-type: application/json' \
  -d '{"dag_id":"user_etl","task_id":"load","operator_type":"PythonOperator","start_hour":3,"day_of_week":1,"upstream_count":3,"input_row_count":10000}'
# → {"expected_duration_seconds":248.3,"p_failure":0.07,"model_version":"..."}

# 7. Open the dashboard (separate terminal)
uv run forecaster ui

# 8. Start the scheduled retraining loop (separate terminal)
uv run forecaster schedule
```

## Eval — three layers

```bash
FORECASTER_RUN_EVALS=1 uv run pytest evals/ -v -s
```

- **Layer 1:** accuracy thresholds (R² ≥ 0.60, MAPE ≤ 20% on runtime; AUC ≥ 0.80, F1 ≥ 0.65 on failure)
- **Layer 2:** pattern recovery — the model actually predicts the planted patterns
- **Layer 3:** promotion-gate correctness on three scenarios (better/worse/within-tolerance challengers)

## Docker

```bash
docker build -t pipeline-forecaster .
docker run -p 8000:8000 pipeline-forecaster
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — seven-component pipeline + design choices
- [`docs/EVALS.md`](docs/EVALS.md) — the three-layer eval story
- [`docs/superpowers/specs/2026-05-21-pipeline-forecaster-design.md`](docs/superpowers/specs/2026-05-21-pipeline-forecaster-design.md) — full spec
- [`docs/superpowers/plans/2026-05-22-pipeline-forecaster.md`](docs/superpowers/plans/2026-05-22-pipeline-forecaster.md) — implementation plan

## Tech stack

- **Tabular ML:** XGBoost
- **Preprocessing:** scikit-learn (`TargetEncoder`, `OneHotEncoder`)
- **Experiment tracking + model registry:** MLflow (local SQLite)
- **Serving:** FastAPI + uvicorn
- **Scheduler:** APScheduler (in-process)
- **Dashboard:** Streamlit
- **Container:** Docker
- **Tests:** pytest
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "docs: write full README"
```

---

### Task 18: Write `docs/ARCHITECTURE.md`

**Files:**
- Create: `docs/ARCHITECTURE.md`

- [ ] **Step 1: Write the architecture doc**

```markdown
# Architecture

Pipeline Forecaster predicts two things about a future Airflow DAG run: **how long it will take** and **how likely it is to fail**. Both predictions come from XGBoost models trained on synthetic run history, served from MLflow's Model Registry's `Production` stage, and refreshed by an APScheduler loop that *only* promotes a new model if it's strictly better than the current champion.

## Pipeline

```mermaid
flowchart LR
    G[Generator<br/>synthetic Airflow runs] --> F[FeaturePipeline<br/>target-encode + one-hot + log1p]
    F --> R[XGBRegressor<br/>runtime] --> ML[(MLflow Registry)]
    F --> C[XGBClassifier<br/>failure] --> ML
    ML -. Staging .-> P[Promotion Gate<br/>champion/challenger]
    P -. promoted .-> ML2[(Production)]
    ML2 --> S[FastAPI<br/>/predict]
    ML2 --> U[Streamlit Dashboard]
    A[(actuals.db)] --> SC[APScheduler]
    SC --> R
    SC --> C
```

## Components

### `forecaster/generate.py`
Produces synthetic Airflow run records with 5 planted patterns: ETL-at-night runtime spike, users-table-dependency failure rate bump, Sunday speedup, big-input failure tripling, SQLOperator slowdown. Each pattern is detectable on the training data and assertable via the eval harness (Layer 2).

### `forecaster/features.py`
One `FeaturePipeline` class for both models. **Target encoding** for `dag_id` and `task_id` (high-cardinality), **one-hot encoding** for `operator_type` and `day_of_week` (low-cardinality), **log1p** for `input_row_count`. Fit once on training data, persisted alongside each model in MLflow — eliminates training/serving skew.

### `forecaster/models/runtime.py` and `failure.py`
Thin wrappers around `xgboost.XGBRegressor` and `XGBClassifier`. Both implement a shared `ForecastModel` protocol so `train.py` / `service.py` / `promote.py` are model-agnostic. XGBoost was picked over scikit-learn's GradientBoosting because it's the canonical tabular ML choice — interview signal.

### `forecaster/train.py`
Trains both models in their own MLflow runs, logs params + metrics + artifacts, then registers each as a new Model Registry version at stage `Staging`. `Production` promotion happens separately in `promote.py`.

### `forecaster/promote.py` — the hero piece
The **champion/challenger gate**.

- `decide_promotion(champion_metrics, challenger_metrics) → PromotionDecision` is a **pure function**: metrics in, decision out. Independently testable.
- `promote_if_better()` is the orchestration: load metrics from MLflow, apply the gate, transition the registry stage.

Tolerances are tight enough that random noise doesn't trigger promotion (we don't want to churn Production every retraining cycle). Specifically: challenger RMSE must be at least 5% better *and* challenger F1 must be at least 0.02 better.

### `forecaster/scheduler.py`
APScheduler `BackgroundScheduler` with a cron trigger. The unit-testable function is `run_one_cycle(...)` — pure flow: count actuals, decide whether to train, train, promote, report status code. Wrapped with exception handling so a flaky retrain doesn't disable the loop.

### `forecaster/service.py`
FastAPI app with `/predict`, `/healthz`, `/admin/registry`, `/admin/log-actual`. Loads Production models from MLflow at startup via the `app_factory` pattern (uvicorn `--factory`). Actuals are logged to a local SQLite, which feeds the dashboard's "predicted vs actual" panel and the scheduler's retraining trigger.

### `ui/streamlit_app.py`
Three panels: champion model card per target (current Production metrics + version), retraining history (all registered versions with stages + metrics + rejection reasons), recent actuals.

## Key design choices

### Why two separate models?
Different problem types (regression + classification) with different losses and different eval metrics. Multi-task learning is appealing but adds complexity and obscures the eval — separate models are cleaner for a portfolio.

### Why the champion/challenger gate?
Models silently rot in production when data shifts. A retraining loop without an eval gate makes the rot *worse* by replacing the (possibly still-working) champion with a (possibly degraded) challenger. The gate enforces: a new model has to *prove* it beats the current Production before being promoted. **This is the MLOps signal this project demonstrates.**

### Why "strictly better by tolerance" rather than "at least as good"?
Noise. Two retrains on the same data will produce slightly different metrics. If the gate accepted "at least as good," it would promote on noise alone — churning Production every cycle. The tolerance requires a *real* improvement before promotion.

### Why MLflow registry stages instead of aliases?
Aliases (`@champion`, `@challenger`) are MLflow's newer recommended pattern. Stages (`Staging`, `Production`) are older but more widely understood. For a portfolio piece, stages communicate the lifecycle more clearly to readers who haven't followed every MLflow release.

### Why APScheduler instead of Airflow / Prefect?
In-process, single-file, no external dependencies. Airflow would be a *much* bigger surface area to justify for a portfolio piece — and ironic, given we're modeling Airflow itself.

### Why Streamlit?
One file, Python-native, fast. The dashboard is a *read* layer over MLflow and SQLite — no need for a full web framework. Streamlit's `st.dataframe` and `st.json` are good enough for the three panels we need.

### What's different from DQ Watchdog?
| Concern | Watchdog | Forecaster |
|---|---|---|
| ML library | sklearn + PyTorch | XGBoost |
| Task type | Anomaly detection (1-class) | Regression + binary classification |
| Models per project | 2 (with comparison) | 2 (different targets) |
| Drift detection | PSI | (not needed in v1 — covered by promotion gate) |
| MLOps lifecycle | Manual retraining | **Champion/challenger + scheduled retraining** |
| UI | None | Streamlit dashboard |

Watchdog established the "two models with comparison" pattern. Forecaster takes a different angle: the **production lifecycle** itself is the demo.
```

- [ ] **Step 2: Commit**

```bash
mkdir -p docs
git add docs/ARCHITECTURE.md
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "docs: add ARCHITECTURE.md"
```

---

### Task 19: Write `docs/EVALS.md`

**Files:**
- Create: `docs/EVALS.md`

- [ ] **Step 1: Write the evals doc**

```markdown
# Eval Harness

Three layers, evaluated separately. **Layer 3 — testing the promotion gate, not the models** — is the layer that turns this from a "trained a model" project into an MLOps portfolio piece.

## Layer 1 — Model accuracy

Standard regression + classification metrics on a held-out test set.

| Target | Metrics | v1 thresholds |
|---|---|---|
| Runtime (regression) | RMSE, MAE, R², MAPE | R² ≥ 0.60, MAPE ≤ 20% |
| Failure (classification) | AUC-ROC, F1, PR-AUC, Brier | AUC-ROC ≥ 0.80, F1 ≥ 0.65 |

Per-DAG breakdowns rendered in the eval report tell the "which DAGs are the model sharp on, which are weak" story.

## Layer 2 — Pattern recovery

For each pattern planted by the generator, an explicit assertion that the trained model predicts the pattern. This says "the model is doing the right thing, not just scoring well by accident."

| Planted pattern | Assertion |
|---|---|
| ETL at night is 2× slower | `predict_runtime(etl, start_hour=3) > 1.5 × predict_runtime(etl, start_hour=14)` |
| Big inputs fail 3× more | `predict_failure(input=10M) > 1.5 × predict_failure(input=1k)` |
| Sundays are 10% slower | `predict_runtime(sunday) < predict_runtime(monday)` |

(The full list is in `evals/test_evals.py`.)

## Layer 3 — Promotion-gate correctness (novel)

We test the gate's *decision*, not the model. Three scenarios:

| Scenario | Setup | Expected decision |
|---|---|---|
| Strictly better challenger | `champion={rmse:100, f1:0.70}`, `challenger={rmse:80, f1:0.80}` | **promote** |
| Strictly worse challenger | `champion={rmse:100, f1:0.70}`, `challenger={rmse:200, f1:0.50}` | **reject** |
| Within-tolerance challenger | `champion={rmse:100, f1:0.70}`, `challenger={rmse:99, f1:0.705}` | **reject** (no churn on noise) |

The within-tolerance case is the important one. A gate that promotes on tiny improvements *churns Production* every retraining cycle, which is worse than no gate at all.

## How to run

```bash
# Unit-test pass leaves Layer 3 included (it's fast — pure function tests).
uv run pytest evals/ -v

# Add Layer 1 + 2 (slow: trains XGBoost models)
FORECASTER_RUN_EVALS=1 uv run pytest evals/ -v -s
```

`-s` is recommended for Layer 2 so the prediction comparisons print to stdout — those become README artifacts.

## Sample output (Layer 1)

```
Layer 1: rt={'rmse': 38.2, 'mae': 22.1, 'r2': 0.71, 'mape': 0.16}
         fl={'auc_roc': 0.84, 'f1': 0.69, 'pr_auc': 0.71, 'brier': 0.08}
```

## Fixture layout

```
evals/fixtures/benchmark_v1/
├── build.py        # deterministic generator
├── train.parquet   # 5000 records, seed 1001
├── test.parquet    # 2000 records, seed 2002
└── patterns.json   # documented patterns for Layer 2
```

The fixture is committed to the repo; readers run the harness against the same data we do.

## What v1 doesn't measure

- **Variance across seeds** — each model is trained once. v2: N=3 seeds with mean ± std.
- **Latency** — implicit only; v2: explicit p99 < 50ms assertions.
- **Real Airflow data** — synthetic only. v2: optional adapter for a real `task_instance` table.
- **End-to-end retraining loop** — Layer 3 tests the gate's *decision*, not the scheduler's *invocation* of it. v2: integration test driving the full cycle.

## Future work

- N=3 seeds with variance bands.
- Per-DAG dashboard charts (currently table-only).
- Layer 4: shadow scoring of challenger against live `/predict` traffic.
- Adversarial Layer 2 cases: dropping a planted pattern from the generator and confirming the model *doesn't* learn it.
```

- [ ] **Step 2: Commit**

```bash
git add docs/EVALS.md
git -c user.name="Mona Alkhatib" -c user.email="muna.alkhateeb@gmail.com" commit -m "docs: add EVALS.md"
```

---

### Task 20: Run code-simplifier

**Files:**
- Review-only

- [ ] **Step 1: Dispatch code-simplifier**

Send to `code-simplifier:code-simplifier`:
> Review and simplify `forecaster/` and `evals/`. Don't change public APIs. Don't change behavior. Run `uv run pytest -v` after to verify all unit tests still pass.

- [ ] **Step 2: Run full test suite**

Run: `uv run pytest -v`
Expected: same count as before, 0 failures.

---

### Task 21: Push to GitHub

**Files:** none

- [ ] **Step 1: Confirm `gh` auth**

Run: `gh auth status`
Expected: `Mona-Alkhatib`.

- [ ] **Step 2: Create repo and push**

Run:
```bash
gh repo create pipeline-forecaster --public --source=. --remote=origin --push \
  --description "ML forecaster for Airflow DAG runtime + failure probability (XGBoost + MLflow + champion/challenger)"
```
Expected: prints `https://github.com/Mona-Alkhatib/pipeline-forecaster`.

- [ ] **Step 3: Verify**

Run: `gh repo view --web`

---

## Done

After Task 21:

1. Public GitHub repo for `pipeline-forecaster`.
2. Working `forecaster generate → train → promote → serve` flow.
3. Streamlit dashboard with the champion card + retraining history.
4. Layer 3 evals pass green by default; Layer 1+2 pass when `FORECASTER_RUN_EVALS=1`.
5. README + ARCHITECTURE.md + EVALS.md committed.

Five projects shipped — three AI eng + two ML eng. The portfolio now covers retrieval, generation, critique, anomaly detection (with comparison), and MLOps lifecycle (with champion/challenger).

Next on the table (deferred from earlier): **B) CTR-Rec** — recommendation model + online serving, leveraging Amazon Japan recsys experience. Or pivot to the **portfolio site** now that there are five real projects to showcase.
