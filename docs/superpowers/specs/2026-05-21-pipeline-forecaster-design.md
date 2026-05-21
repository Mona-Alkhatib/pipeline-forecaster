# Pipeline Forecaster — Design Spec

**Date:** 2026-05-21
**Author:** Mona Alkhatib (with Claude Code)
**Status:** Approved (brainstorming → writing-plans)

---

## 1. Vision

**Pipeline Forecaster** predicts two things about a future Apache Airflow DAG run, given its metadata before it starts: **how long it will take** (regression) and **how likely it is to fail** (classification). It serves both predictions behind one FastAPI endpoint, retrains on a schedule with a **champion/challenger** promotion gate, and surfaces predictions vs. actuals in a Streamlit dashboard.

This is the fifth project in a portfolio bridging data engineering to AI / ML engineering, and the second on the ML Engineer track:

| Project | Track | What it demonstrates |
|---|---|---|
| Lineage Oracle | AI eng | retrieval + agents |
| DQ Test Generator | AI eng | structured generation |
| dbt Sentinel | AI eng | structured critique |
| DQ Watchdog | ML eng | classical + DL anomaly detection + drift |
| **Pipeline Forecaster** | **ML eng** | **regression + classification + MLOps lifecycle (model registry, champion/challenger, scheduled retraining)** |

### Example flow

```
$ forecaster generate            # synthetic Airflow run history
$ forecaster train               # train both XGBoost models, register as Staging
$ forecaster promote             # champion/challenger gate → Production
$ forecaster serve               # FastAPI on :8000
$ curl -X POST :8000/predict -d '{"dag_id": "user_etl", "operator_type": "PythonOperator", ...}'
  {"expected_duration_seconds": 245.6, "p_failure": 0.04, "model_version": "..."}
$ forecaster schedule            # start the APScheduler retrain loop
$ forecaster ui                  # Streamlit dashboard at :8501
```

---

## 2. Goals & non-goals

### Goals (v1)

1. Synthetic generator producing Airflow run records with planted patterns (operator effects, time-of-day, day-of-week, input scale).
2. Two XGBoost models — `XGBRegressor` (runtime) and `XGBClassifier` (failure) — sharing one feature pipeline.
3. MLflow model registry with `Staging` / `Production` stages.
4. **Champion/challenger gate** — new models only promote if they beat the current Production on a held-out validation set within tolerance.
5. Scheduled retraining via APScheduler (in-process, cron-style).
6. FastAPI service with `/predict`, `/healthz`, `/admin/registry`, `/admin/log-actual`.
7. Streamlit dashboard showing recent predictions vs. actuals, current champion model card, and retraining history.
8. Three-layer eval suite: model accuracy, pattern recovery, promotion-gate correctness.

### Non-goals (v1)

- Real Airflow instance integration. Synthetic data only; readers can adapt the feature shape to their own Airflow database.
- Drift-triggered retraining. Scheduled-only for v1; drift triggers are v2.
- Distributed training. Single-machine sklearn/XGBoost training.
- Web auth / multi-tenancy. Local-only.
- Hyperparameter tuning frameworks (Optuna, Ray Tune). Fixed defaults; tuning is v2.
- A/B testing of competing models against live traffic. Champion/challenger compares against held-out eval data, not live traffic.

---

## 3. Architecture

Seven components in a clean pipeline. The novel piece compared to DQ Watchdog is the **promotion gate + scheduler** — Forecaster's MLOps hero feature.

```
1. Generator  →  2. Features  →  3. Models             →  4. Eval
                                  (XGBRegressor +          (per-DAG metrics
                                   XGBClassifier)           for both targets)
                                       ↓ MLflow (Staging)
                                  7. Scheduler  →  Promote (gate)  →  MLflow (Production)
                                       ↓                                   ↓
                                  Logs results to MLflow tags         5. Service (FastAPI)
                                                                          ↑
                                                                      Loads Production model
                                                                          ↓
                                                                      6. Streamlit Dashboard
```

### 3.1 Generator — `forecaster/generate.py`

**Inputs:** seed, num_runs (default 5000), planted_patterns (default the v1 standard set).

**Output:** parquet of run records.

**Features per record:**

| Field | Type | Notes |
|---|---|---|
| `dag_id` | categorical | one of 10 deterministic DAG names |
| `task_id` | categorical | varies per DAG |
| `operator_type` | categorical | `BashOperator`, `PythonOperator`, `SQLOperator`, `SparkSubmitOperator`, `KubernetesPodOperator` |
| `start_hour` | int 0–23 | wall-clock start hour |
| `day_of_week` | int 0–6 | 0=Monday |
| `upstream_count` | int | number of upstream tasks completed |
| `input_row_count` | int | log-normally distributed (1k–10M) |

**Targets per record:**
- `duration_seconds` (float)
- `failed` (bool)

**Planted v1 patterns:**
1. ETL DAGs (`*_etl`) at hours 0–4 are 2× slower.
2. DAGs depending on `users` table fail 5% more often.
3. Sundays (`day_of_week == 6`) have 10% lower mean runtimes.
4. `input_row_count > 1M` runs fail 3× more often.
5. `SQLOperator` is on average 30% slower than `BashOperator` on the same DAG.

Deterministic given a seed. Patterns are documented and queryable so the eval suite can assert recovery.

### 3.2 Features — `forecaster/features.py`

Single `FeaturePipeline` class. `fit(df)` learns:
- **One-hot encoding** for low-cardinality categoricals (`operator_type`, `day_of_week`).
- **Target encoding** for high-cardinality categoricals (`dag_id`, `task_id`) — mean target per category, **computed on train split only**. Unknown categories at predict time map to the global mean.
- **Numeric transforms** — `log1p(input_row_count)`, untouched `upstream_count` / `start_hour`.

`transform(df)` returns a `numpy.ndarray`. Persisted as `feature_pipeline.pkl` in MLflow alongside each model.

The pipeline is fit *once per training run* on the train split. Both models consume the same transformed matrix.

### 3.3 Models

**`forecaster/models/runtime.py`** — Runtime regressor
- `xgboost.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, early_stopping_rounds=10)`
- `fit(X_train, y_train, X_val, y_val)` — early stopping on val RMSE
- `predict(X) → np.ndarray` of seconds
- `save`/`load` via XGBoost's native JSON format

**`forecaster/models/failure.py`** — Failure classifier
- `xgboost.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, objective="binary:logistic", early_stopping_rounds=10)`
- `fit(X_train, y_train, X_val, y_val)` — early stopping on val log-loss
- `predict_proba(X) → np.ndarray` of `[1-p, p]`
- `save`/`load` via XGBoost's native JSON format

Both implement a shared `ForecastModel` protocol so `train.py` / `service.py` / `promote.py` can iterate over them without per-model branches.

### 3.4 Training orchestration — `forecaster/train.py`

`train_both(df, val_fraction=0.2) -> dict[str, run_id]`:
1. Fit `FeaturePipeline` on train split.
2. For each model:
   - `mlflow.start_run(run_name=model_name)`
   - Log params (hyperparams, train/val sizes, planted-pattern config used)
   - Fit with early stopping
   - Log metrics (RMSE / AUC / etc. on val)
   - Log artifacts (model + feature_pipeline)
   - Register the resulting model to MLflow Model Registry as `<model_name>` with **stage = `Staging`**.

### 3.5 Promotion gate — `forecaster/promote.py`

`promote_if_better(*, eval_df) -> dict[str, decision]`:
1. Load **current Production** model for each target (if any). If none, promote current `Staging` unconditionally.
2. Load **current Staging** model for each target.
3. Score both on the provided held-out `eval_df`.
4. Apply the gate. The challenger must be **strictly better** by at least the tolerance — being merely "not worse" is not enough (we don't want to churn Production on noise):
   - **Runtime:** challenger RMSE must be ≤ champion RMSE × (1 − TOLERANCE_RUNTIME), default tolerance 0.05 (i.e., at least 5% better RMSE).
   - **Failure:** challenger F1 must be ≥ champion F1 + TOLERANCE_FAILURE, default tolerance 0.02 (i.e., at least 0.02 higher F1).
5. If both targets pass: promote Staging → Production, archive previous Production.
6. Either way, **log the decision and metric comparison as MLflow tags** on the Staging run so the dashboard renders the story.

Tolerances exist so we don't churn the production model on small noise. The gate logic is its own testable function (pure: metrics in, decision out).

### 3.6 Eval — `forecaster/eval.py`

Per-DAG metrics for both targets, plus aggregate. See §4.

### 3.7 Service — `forecaster/service.py`

FastAPI app with endpoints:

| Method + Path | Purpose |
|---|---|
| `POST /predict` | Accepts a feature dict, returns runtime + failure_prob + model_version. |
| `GET /healthz` | 200 if both Production models loaded; 503 otherwise. |
| `GET /admin/registry` | Current Production champion's metadata + last 3 promotion records. |
| `POST /admin/log-actual` | Logs actual duration + outcome for a previously-predicted run. Backs the dashboard's "predicted vs actual" panel and the drift feedback (deferred to v2). |

Loads from MLflow `models:/<name>@Production` (or the latest in stage `Production`) at startup via a `lifespan` handler.

### 3.8 Scheduler — `forecaster/scheduler.py` (the hero piece)

Uses APScheduler `BackgroundScheduler` with a cron trigger (default: every day at 02:00 local time).

Each tick runs:
1. Read all actuals logged since last retrain from a SQLite (`actuals.db`).
2. If fewer than `MIN_ACTUALS_TO_RETRAIN` (default 100) new actuals, skip.
3. Combine with the existing training set, refit `FeaturePipeline`, retrain both models.
4. Register the new models to `Staging`.
5. Invoke `promote_if_better(eval_df=held_out_validation)`.
6. Log the cycle outcome.

The scheduler restarts on transient failures (exponential backoff, max 5 attempts) so a flaky retrain doesn't silently disable the loop.

### 3.9 Streamlit Dashboard — `ui/streamlit_app.py`

Three panels:
1. **Recent predictions** — table of last N predictions joined with logged actuals (when available). Color-coded residuals.
2. **Champion model card** — current Production model's per-DAG metrics, registered timestamp, total accumulated training data.
3. **Retraining history** — timeline of challenger evals, marked promoted vs rejected, with the metric deltas that drove each decision.

All data comes from MLflow's tracking store + the actuals SQLite. The UI is a thin read-layer over the library.

### 3.10 CLI — `forecaster/cli.py`

```
forecaster generate              # synthetic data → data/runs.parquet
forecaster train                 # train both, register as Staging
forecaster promote               # run champion/challenger gate
forecaster eval                  # per-DAG metrics
forecaster serve                 # FastAPI server (loads Production)
forecaster ui                    # Streamlit dashboard
forecaster retrain               # one-shot retrain + gate (no scheduler)
forecaster schedule              # start APScheduler in foreground
```

---

## 4. Eval strategy

Three layers, evaluated separately.

### 4.1 Layer 1 — Model accuracy

Per-target metrics on a held-out test set generated with a different seed than train.

| Target | Metrics | v1 thresholds |
|---|---|---|
| Runtime (regression) | RMSE, MAE, R², MAPE | R² ≥ 0.60, MAPE ≤ 20% |
| Failure (classification) | AUC-ROC, F1, PR-AUC, Brier score | AUC-ROC ≥ 0.80, F1 ≥ 0.65 |

Plus per-DAG breakdowns rendered as a markdown table in `eval_report.md` (becomes part of the README's portfolio story).

### 4.2 Layer 2 — Pattern recovery (trust)

We assert the model learned the planted patterns. For each planted pattern, construct two synthetic input rows that differ only on the relevant feature, and assert the prediction reflects the pattern.

| Planted pattern | Assertion |
|---|---|
| ETL at night is 2× slower | `predict_runtime(etl_dag, start_hour=3) ≥ 1.5 × predict_runtime(etl_dag, start_hour=14)` |
| Big inputs fail more | `predict_failure(input=10M) ≥ 2 × predict_failure(input=1k)` (same DAG) |
| Sundays slower | `predict_runtime(day=Sun) > predict_runtime(day=Mon)` (same DAG, hour) |
| SQLOperator slower | `predict_runtime(SQLOperator) > predict_runtime(BashOperator)` (same DAG) |
| Users-dep fails more | `predict_failure(users_dep_dag) > predict_failure(non_users_dag)` |

Pattern recovery says "the model learned the right *thing*, not just scored well by accident."

### 4.3 Layer 3 — Promotion-gate correctness (novel)

We construct three scenarios and assert the gate's decision in each.

| Scenario | Setup | Expected gate decision |
|---|---|---|
| Strictly better challenger | Train challenger on 2× the data, all else equal | **promote** |
| Strictly worse challenger | Train challenger on label-corrupted data (10% flipped) | **reject** |
| Within-tolerance challenger | Train challenger with a different seed; metrics within tolerance | **reject** (no churn on noise) |

Layer 3 tests the gate, not the model. This is the MLOps signal.

### 4.4 Runner

`pytest evals/test_evals.py -v` — Layer 1 + 2 parametrize over the standard fixture; Layer 3 dynamically constructs the three scenarios. Slow (~30s — XGBoost training); skipped unless `FORECASTER_RUN_EVALS=1`.

---

## 5. Project layout

```
pipeline-forecaster/
├── forecaster/
│   ├── __init__.py
│   ├── models_types.py          # Pydantic: RunRecord, PredictRequest, PredictResponse, PromotionDecision
│   ├── generate.py              # synthetic Airflow runs
│   ├── features.py              # FeaturePipeline (target encoding + one-hot + log1p)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py              # ForecastModel Protocol
│   │   ├── runtime.py           # XGBRegressor wrapper
│   │   └── failure.py           # XGBClassifier wrapper
│   ├── train.py                 # train both, register to MLflow Staging
│   ├── promote.py               # champion/challenger gate
│   ├── eval.py                  # per-DAG metrics for both targets
│   ├── service.py               # FastAPI app
│   ├── scheduler.py             # APScheduler retraining loop
│   └── cli.py                   # Typer CLI
├── ui/
│   └── streamlit_app.py
├── evals/
│   ├── fixtures/benchmark_v1/   # train.parquet, test.parquet, patterns.json
│   ├── conftest.py
│   └── test_evals.py            # Layer 1 + 2 + 3
├── tests/                       # unit tests
├── Dockerfile
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
└── docs/
    ├── ARCHITECTURE.md
    ├── EVALS.md
    └── superpowers/
        ├── specs/2026-05-21-pipeline-forecaster-design.md
        └── plans/2026-05-21-pipeline-forecaster.md  (next)
```

**Responsibility split:**
- `generate.py` — pure RNG, no I/O beyond writing files
- `features.py` — pure transforms; fit-once, transform-many
- `models/runtime.py`, `models/failure.py` — single-model wrappers around XGBoost
- `train.py` — only file that talks to MLflow at training time
- `promote.py` — pure decision function (metrics in, decision out) + MLflow registry I/O
- `eval.py` — pure metrics, no I/O
- `service.py` — only file that runs FastAPI
- `scheduler.py` — only file that runs APScheduler
- `cli.py` — orchestrates the above

---

## 6. Stack

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Matches the rest of the portfolio |
| Tabular ML | **XGBoost** | Canonical for ML eng portfolios; new tool for this portfolio |
| Preprocessing | scikit-learn (StandardScaler, OneHotEncoder) | Standard |
| Experiment tracking | MLflow (local SQLite) | Same as Watchdog; now with model registry stages |
| Serving | FastAPI + uvicorn | Same |
| Dashboard | Streamlit | Lightweight; one file |
| Scheduler | APScheduler | In-process, cron-style; simpler than Airflow/Prefect for a portfolio piece |
| Container | Docker (`python:3.11-slim`) | Same |
| Data | pandas + pyarrow (parquet) | Same |
| Schema validation | Pydantic v2 | Same |
| CLI | Typer | Same |
| Test framework | pytest | Same |
| Package mgr | uv | Same |
| Lint/format | ruff | Same |
| Build backend | hatchling | Same |

No LLM API in this project. No Anthropic dependency. (Same as DQ Watchdog.)

---

## 7. Error handling

- **`forecaster serve` with no models in Production stage:** refuse to start with a clear error pointing at `forecaster train && forecaster promote`. Never serve a placeholder.
- **`/predict` with malformed payload:** Pydantic returns 422 with field-level errors.
- **Unknown `dag_id` or `task_id` at predict time:** target-encode to global mean; log warning.
- **`/admin/log-actual` for an unknown prediction:** log with `prediction_unknown` tag; still recorded.
- **Scheduler tick with too few new actuals:** skip with logged note; don't crash the loop.
- **Scheduler tick raises:** caught by APScheduler's error handler + a wrapper that restarts the job on exponential backoff (max 5 attempts).
- **Challenger fails the gate:** logged on the Staging run with comparison metrics; surfaced in the dashboard's "rejected challengers" panel.
- **MLflow store unreachable at serve time:** fall back to disk-loaded models from `models/production/` (if present); warn loudly.

---

## 8. Testing strategy

### 8.1 Unit tests (`tests/`)

- `test_generate.py` — deterministic given seed; planted patterns appear in the *training* data; ranges valid.
- `test_features.py` — target encoding fit-only-on-train; unknown categories map to mean; shapes correct.
- `test_runtime.py`, `test_failure.py` — XGBoost trains on tiny data; predictions in expected shape and dtype; save/load round-trips.
- `test_promote.py` — gate logic is a pure function: feed (champion_metrics, challenger_metrics, tolerances), assert decision.
- `test_service.py` — FastAPI test client; all endpoints; 422 on malformed input; 503 when no Production model is loaded.
- `test_scheduler.py` — mock job runs once; gate is invoked; restart-on-failure works.
- `test_cli.py` — Typer test client; all subcommands listed.

Target ≥ 90% line coverage on `forecaster/`.

### 8.2 Integration test

End-to-end smoke: `generate → train → promote → predict` in a tmp_path with tiny configs. Asserts wiring.

### 8.3 Eval harness (`evals/`)

The three-layer evals from §4. Slow (~30s); skipped unless `FORECASTER_RUN_EVALS=1`.

---

## 9. Open questions / future work

- **Drift-triggered retraining** — monitor prediction-vs-actual error in real time; trigger retraining when residual distribution shifts. v2.
- **Real Airflow database integration** — plug-in adapter that pulls runs from a real Airflow's `task_instance` table. v2.
- **Hyperparameter tuning** — Optuna integration for hyperparams + tolerances. v2.
- **A/B routing of live traffic** — split incoming `/predict` traffic between champion and challenger for shadow scoring. v3 — requires a real deployment.
- **Explainability** — SHAP per-prediction explanations exposed via `/predict?explain=true`. v2.
- **More models** — LightGBM, CatBoost, a simple neural baseline. Skipped to avoid repeating Watchdog's comparison framing.

---

## 10. Success criteria for v1

The project is "shippable to portfolio" when:

1. `uv sync && forecaster generate && forecaster train && forecaster promote && forecaster eval` works from a fresh clone.
2. `forecaster serve` starts on port 8000 and responds to `/predict`.
3. `forecaster ui` opens a Streamlit dashboard showing recent predictions and the champion model card.
4. `docker build . && docker run -p 8000:8000 ...` works.
5. Layer 1 eval thresholds met: R² ≥ 0.60, MAPE ≤ 20% on runtime; AUC-ROC ≥ 0.80, F1 ≥ 0.65 on failure.
6. Layer 2 (pattern recovery) all assertions pass.
7. Layer 3 (promotion gate) all three scenarios behave as expected: promote / reject / reject.
8. README, ARCHITECTURE.md, EVALS.md committed.
9. Repo deployed to https://github.com/Mona-Alkhatib/pipeline-forecaster.
