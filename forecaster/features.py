"""Feature pipeline: target encoding for high-cardinality categoricals,
one-hot for low-cardinality, log1p for input_row_count, untouched ints
elsewhere.

Fit-once, transform-many. Persisted as a single pickle alongside each
model in MLflow.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

FEATURE_COLUMNS = [
    "dag_id",
    "task_id",
    "operator_type",
    "start_hour",
    "day_of_week",
    "upstream_count",
    "input_row_count",
]

# Low-cardinality categoricals get one-hot; high-cardinality get target encoding.
ONE_HOT_COLUMNS = ["operator_type", "day_of_week"]
TARGET_ENCODE_COLUMNS = ["dag_id", "task_id"]
NUMERIC_COLUMNS = ["start_hour", "upstream_count", "input_row_count"]


class FeaturePipeline:
    def __init__(self) -> None:
        self.numeric_columns_: list[str] = NUMERIC_COLUMNS.copy()
        self._target_encoders: dict[str, TargetEncoder] = {}
        self._one_hot_encoder: OneHotEncoder | None = None
        self._fitted = False

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> None:
        # Target encoders are per-column to keep the encoded value scalar per row.
        for col in TARGET_ENCODE_COLUMNS:
            enc = TargetEncoder(target_type="continuous")
            enc.fit(df[[col]].astype(str), y)
            self._target_encoders[col] = enc

        self._one_hot_encoder = OneHotEncoder(
            handle_unknown="ignore", sparse_output=False
        )
        self._one_hot_encoder.fit(df[ONE_HOT_COLUMNS].astype(str))

        self._fitted = True

    def _first_numeric_col(self) -> int:
        """Column offset where NUMERIC_COLUMNS begin in the transformed matrix."""
        if not self._fitted or self._one_hot_encoder is None:
            return 0
        one_hot_width = len(self._one_hot_encoder.get_feature_names_out(ONE_HOT_COLUMNS))
        return len(TARGET_ENCODE_COLUMNS) + one_hot_width

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeaturePipeline must be fit before transform.")
        assert self._one_hot_encoder is not None

        target_encoded = np.column_stack(
            [
                self._target_encoders[col].transform(df[[col]].astype(str)).reshape(-1)
                for col in TARGET_ENCODE_COLUMNS
            ]
        )
        one_hot = self._one_hot_encoder.transform(df[ONE_HOT_COLUMNS].astype(str))

        numeric = df[NUMERIC_COLUMNS].to_numpy(dtype=float)
        # Log1p the input_row_count column in place.
        irc_idx = NUMERIC_COLUMNS.index("input_row_count")
        numeric[:, irc_idx] = np.log1p(numeric[:, irc_idx])

        return np.hstack([target_encoded, one_hot, numeric])

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> FeaturePipeline:
        with Path(path).open("rb") as f:
            return pickle.load(f)
