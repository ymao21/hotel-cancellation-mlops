"""Airflow DAG: the MLflow experiments in src/experiments.py, triggered by hand.

validate_raw_data -> exp_split -> exp_duplicates -> exp_threshold -> exp_budget

Separate from `hotel_cancellation_pipeline` on purpose: experiments compare variants and log
runs to MLflow (tag step=experiment), but never write data/processed/, the pipeline's
metrics files or the Model Registry, so they can't change the model that is served.

The tasks run one after another, not in parallel: every FLAML search uses all CPU cores
for a fixed time, so searches running side by side would each try fewer models.

Trigger it from the UI with "Trigger DAG w/ config" to change the search time, e.g.
    {"time_budget": 60, "budgets": "60 300"}
Defaults take about 40 minutes in total.
"""

from __future__ import annotations

import os
import shlex
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:  # Airflow 3.x
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.sdk import DAG, Param
except ImportError:  # Airflow 2.x
    from airflow import DAG
    from airflow.models.param import Param
    from airflow.operators.bash import BashOperator

# Docker sets both (see docker-compose.yml). Elsewhere: this repo and the current Python.
PROJECT_ROOT = os.environ.get("HOTEL_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
PYTHON = os.environ.get("HOTEL_PYTHON", sys.executable)
CD = f"cd {shlex.quote(PROJECT_ROOT)} && "


def experiment(exp: str, extra: str = "", **kwargs) -> BashOperator:
    """A task that runs one experiment: python -m src.experiments --exp <exp>."""
    command = (CD + f"{shlex.quote(PYTHON)} -m src.experiments --exp {exp} "
               "--time-budget {{ params.time_budget }}" + extra)
    return BashOperator(task_id=f"exp_{exp}", bash_command=command, **kwargs)


with DAG(
    dag_id="hotel_experiments",
    description="MLflow experiments: split, duplicates, decision threshold, AutoML budget",
    start_date=datetime(2026, 1, 1),
    schedule=None,  # manual only
    catchup=False,
    max_active_runs=1,
    params={
        "time_budget": Param(120, type="integer", minimum=10,
                             description="FLAML seconds per search (per family for budget)"),
        "budgets": Param("60 300 900", type="string", pattern=r"^[0-9]+( [0-9]+)*$",
                         description="Budget sweep in seconds, space separated"),
    },
    default_args={"owner": "hotel-mlops-team", "retries": 0,
                  "execution_timeout": timedelta(hours=1)},
    tags=["mlops", "hotel", "experiments", "mlflow"],
) as dag:
    validate = BashOperator(
        task_id="validate_raw_data",
        bash_command=CD + f"{shlex.quote(PYTHON)} -m src.pipeline --step validate",
    )
    split = experiment("split")
    duplicates = experiment("duplicates")
    threshold = experiment("threshold")
    budget = experiment("budget", " --budgets {{ params.budgets }}",
                        execution_timeout=timedelta(hours=2))

    validate >> split >> duplicates >> threshold >> budget
