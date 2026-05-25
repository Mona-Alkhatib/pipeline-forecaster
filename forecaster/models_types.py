"""Pydantic types used across the pipeline."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class OperatorType(str, Enum):
    BASH = "BashOperator"
    PYTHON = "PythonOperator"
    SQL = "SQLOperator"
    SPARK = "SparkSubmitOperator"
    K8S = "KubernetesPodOperator"


class RunRecord(BaseModel):
    dag_id: str
    task_id: str
    operator_type: OperatorType
    start_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    upstream_count: int = Field(ge=0)
    input_row_count: int = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    failed: bool


class PredictRequest(BaseModel):
    dag_id: str
    task_id: str
    operator_type: OperatorType
    start_hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    upstream_count: int = Field(ge=0)
    input_row_count: int = Field(ge=0)


class PredictResponse(BaseModel):
    expected_duration_seconds: float
    p_failure: float = Field(ge=0.0, le=1.0)
    model_version: str


class PromotionDecision(BaseModel):
    promoted: bool
    reasons: dict[str, str]
    champion_metrics: dict[str, float]
    challenger_metrics: dict[str, float]
