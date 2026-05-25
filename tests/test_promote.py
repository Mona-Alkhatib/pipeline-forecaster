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
