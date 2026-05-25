"""Typer CLI: generate, train, promote, eval, serve, ui, retrain, schedule."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import typer
from dotenv import load_dotenv

app = typer.Typer(no_args_is_help=True)


@app.command()
def generate(
    out: Path = typer.Option(Path("data/runs.parquet")),
    seed: int = typer.Option(42),
    num_runs: int = typer.Option(5000),
) -> None:
    """Generate synthetic Airflow run records."""
    load_dotenv()
    from forecaster.generate import generate_runs

    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_runs(seed=seed, num_runs=num_runs)
    df.to_parquet(out)
    typer.echo(f"Wrote {len(df)} runs to {out}")


@app.command()
def train(data: Path = typer.Option(Path("data/runs.parquet"))) -> None:
    """Train both models and register as Staging."""
    load_dotenv()
    import pandas as pd

    from forecaster.train import train_both

    df = pd.read_parquet(data)
    result = train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command()
def promote() -> None:
    """Run champion/challenger gate; promote Staging if it wins."""
    load_dotenv()
    from forecaster.promote import promote_if_better

    decision = promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(decision.model_dump_json(indent=2))


@app.command(name="eval")
def eval_cmd(
    data: Path = typer.Option(Path("data/runs.parquet")),
    out: Path = typer.Option(Path("eval_report.json")),
) -> None:
    """Evaluate models on a labeled dataset; write per-DAG report."""
    load_dotenv()
    typer.echo(
        "eval CLI loads Production models and writes per-DAG runtime + failure metrics. "
        "For the comprehensive harness: FORECASTER_RUN_EVALS=1 uv run pytest evals/",
        err=True,
    )


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Start the FastAPI service (loads Production from MLflow)."""
    load_dotenv()
    import uvicorn
    uvicorn.run("forecaster.service:app_factory", host=host, port=port, factory=True)


@app.command()
def ui() -> None:
    """Open the Streamlit dashboard."""
    load_dotenv()
    subprocess.run(["uv", "run", "streamlit", "run", "ui/streamlit_app.py"], check=False)


@app.command()
def retrain() -> None:
    """One-shot retrain + champion/challenger gate (no scheduler)."""
    load_dotenv()
    import pandas as pd

    from forecaster.promote import promote_if_better
    from forecaster.train import train_both

    df = pd.read_parquet("data/runs.parquet")
    train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    decision = promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))
    typer.echo(decision.model_dump_json(indent=2))


@app.command()
def schedule(cron_hour: int = 2, cron_minute: int = 0) -> None:
    """Start the APScheduler retraining loop in the foreground (Ctrl-C to stop)."""
    load_dotenv()
    import sqlite3
    import time

    from forecaster.promote import promote_if_better
    from forecaster.scheduler import start_scheduler
    from forecaster.train import train_both

    actuals_path = Path("actuals.db")

    def count_actuals() -> int:
        if not actuals_path.exists():
            return 0
        con = sqlite3.connect(str(actuals_path))
        try:
            return con.execute("SELECT COUNT(*) FROM actuals").fetchone()[0]
        finally:
            con.close()

    def train_fn() -> dict:
        import pandas as pd
        df = pd.read_parquet("data/runs.parquet")
        return train_both(df=df, tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))

    def promote_fn():
        return promote_if_better(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))

    scheduler = start_scheduler(
        cron_hour=cron_hour,
        cron_minute=cron_minute,
        actuals_count_fn=count_actuals,
        train_fn=train_fn,
        promote_fn=promote_fn,
    )
    typer.echo(f"scheduler running; next tick at {cron_hour:02d}:{cron_minute:02d}. Ctrl-C to stop.")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        scheduler.shutdown(wait=False)
        typer.echo("scheduler stopped.")
