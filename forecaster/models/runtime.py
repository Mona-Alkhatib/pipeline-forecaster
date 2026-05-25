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
