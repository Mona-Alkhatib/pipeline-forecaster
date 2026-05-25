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
