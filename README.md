# Pipeline Forecaster

ML forecaster for Airflow DAG runtime + failure probability. Trains XGBoost models on synthetic run history, manages champion/challenger promotion via MLflow registry, serves predictions through FastAPI, and surfaces predictions vs. actuals in a Streamlit dashboard.

(Full README written in Task 17.)
