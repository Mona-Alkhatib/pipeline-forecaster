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
