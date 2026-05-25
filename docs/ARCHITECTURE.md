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
