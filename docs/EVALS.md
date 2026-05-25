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
