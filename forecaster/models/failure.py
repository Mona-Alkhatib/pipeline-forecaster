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
