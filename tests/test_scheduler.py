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
