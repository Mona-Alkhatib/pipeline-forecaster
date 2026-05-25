"""Streamlit dashboard — thin read-layer over MLflow + actuals SQLite.

Three panels:
1. Champion model card per target (current Production metrics + version)
2. Retraining history (all registered versions with stages + metrics)
3. Recent actuals
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import mlflow
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

ACTUALS_DB = Path("actuals.db")

st.set_page_config(page_title="Pipeline Forecaster", layout="wide")
st.title("Pipeline Forecaster")

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db"))


@st.cache_resource
def _mlflow_client() -> mlflow.tracking.MlflowClient:
    return mlflow.tracking.MlflowClient()


def _production_card(model_name: str) -> dict:
    client = _mlflow_client()
    versions = client.get_latest_versions(name=model_name, stages=["Production"])
    if not versions:
        return {"status": "no_production"}
    v = versions[0]
    run = client.get_run(v.run_id)
    return {
        "version": v.version,
        "registered": v.creation_timestamp,
        "metrics": dict(run.data.metrics),
    }


def _all_versions(model_name: str) -> pd.DataFrame:
    client = _mlflow_client()
    versions = client.search_model_versions(f"name='{model_name}'")
    rows = []
    for v in versions:
        run = client.get_run(v.run_id) if v.run_id else None
        rows.append({
            "version": v.version,
            "stage": v.current_stage,
            "created": v.creation_timestamp,
            **(dict(run.data.metrics) if run else {}),
            "tags": dict(v.tags) if v.tags else {},
        })
    return pd.DataFrame(rows).sort_values("created", ascending=False) if rows else pd.DataFrame()


def _recent_actuals() -> pd.DataFrame:
    if not ACTUALS_DB.exists():
        return pd.DataFrame()
    con = sqlite3.connect(str(ACTUALS_DB))
    try:
        return pd.read_sql_query("SELECT * FROM actuals ORDER BY ts DESC LIMIT 100", con)
    finally:
        con.close()


# Panel 1
st.header("Champion Model Card")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Runtime")
    st.json(_production_card("runtime"))
with col2:
    st.subheader("Failure")
    st.json(_production_card("failure"))

# Panel 2
st.header("Retraining History")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Runtime versions")
    st.dataframe(_all_versions("runtime"), use_container_width=True)
with col2:
    st.subheader("Failure versions")
    st.dataframe(_all_versions("failure"), use_container_width=True)

# Panel 3
st.header("Recent Actuals")
st.dataframe(_recent_actuals(), use_container_width=True)
