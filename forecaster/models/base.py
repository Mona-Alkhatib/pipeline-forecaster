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
