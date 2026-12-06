"""Airflow DAG: drift monitoring with Evidently (src/monitoring.py).

monitor_test_control -> monitor_2017_replay -> monitor_out_of_range -> monitor_swapped_columns
  -> monitor_unseen_categories -> monitor_dropped_fields -> monitor_random_values
  -> monitor_prediction_log -> validate_api_clean -> validate_api_random_values
  -> validate_api_swapped -> check_production_drift -> trigger_retraining
                                                       (only if retrain_on_drift is on)

The first six tasks are the drift simulation from the proposal: a clean replay of
post-April 2017 bookings, then the four kinds of corrupted batch. `monitor_prediction_log`
is the production check: the API's log of real requests against the training-period data.
The three validate_api tasks send the test set (clean, then with random lead_time and adr,
then with swapped columns) through the deployed API and score the API's own predictions
against the baseline; they need the api service running with a champion loaded.
If the prediction-log check raises an alert and the `retrain_on_drift` param is true, the
training DAG is triggered.

Every task writes reports/monitoring/drift_<scenario>.html, a JSON verdict in
reports/metrics/monitoring/, rebuilds reports/monitoring_summary.md and logs an MLflow run
(tag step=monitoring). Nothing here touches data/processed/ or the Model Registry.

Fill the prediction log first (API running):  python -m src.monitoring replay --source time
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:  # Airflow 3.x
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.providers.standard.operators.python import ShortCircuitOperator
    from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
    from airflow.sdk import DAG, Param
except ImportError:  # Airflow 2.x
    from airflow import DAG
    from airflow.models.param import Param
    from airflow.operators.bash import BashOperator
    from airflow.operators.python import ShortCircuitOperator
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

# Docker sets both (see docker-compose.yml). Elsewhere: this repo and the current Python.
PROJECT_ROOT = os.environ.get("HOTEL_PROJECT_ROOT", str(Path(__file__).resolve().parents[1]))
PYTHON = os.environ.get("HOTEL_PYTHON", sys.executable)
API_URL = os.environ.get("HOTEL_API_URL", "http://localhost:8000")  # Docker: http://api:8000

SCENARIOS = [  # (task id, scenario)
    ("monitor_test_control", "test"),
    ("monitor_2017_replay", "time"),
    ("monitor_out_of_range", "out_of_range"),
    ("monitor_swapped_columns", "swapped"),
    ("monitor_unseen_categories", "unseen"),
    ("monitor_dropped_fields", "dropped"),
    ("monitor_random_values", "random_values"),
    ("monitor_prediction_log", "log"),
]
VALIDATIONS = [  # (task id, corruption or None): the test set through the deployed API
    ("validate_api_clean", None),
    ("validate_api_random_values", "random_values"),
    ("validate_api_swapped", "swapped"),
]


def monitor(task_id: str, scenario: str) -> BashOperator:
    command = (f"cd {shlex.quote(PROJECT_ROOT)} && "
               f"{shlex.quote(PYTHON)} -m src.monitoring --scenario {scenario}")
    return BashOperator(task_id=task_id, bash_command=command,
                        execution_timeout=timedelta(minutes=20))


def validate_api(task_id: str, corruption: str | None) -> BashOperator:
    extra = f" --corrupt {corruption}" if corruption else ""
    command = (f"cd {shlex.quote(PROJECT_ROOT)} && {shlex.quote(PYTHON)} -m src.monitoring "
               f"validate --url {shlex.quote(API_URL)}{extra}")
    return BashOperator(task_id=task_id, bash_command=command,
                        execution_timeout=timedelta(minutes=20))


def production_alert(**context) -> bool:
    """True (continue to retraining) if the prediction-log check raised an alert."""
    retrain_on_drift = bool(context["params"]["retrain_on_drift"])
    path = Path(PROJECT_ROOT) / "reports" / "metrics" / "monitoring" / "log.json"
    if not path.exists():
        print("No prediction-log result: nothing to do")
        return False
    result = json.loads(path.read_text())
    print(f"status={result.get('status')} alert={result.get('alert')} "
          f"drifted={result.get('drifted_columns')}")
    if not retrain_on_drift:
        print("retrain_on_drift is off: alert recorded, no retraining")
        return False
    return result.get("status") == "ok" and bool(result.get("alert"))


with DAG(
    dag_id="hotel_monitoring",
    description="Evidently drift checks: 2017 replay, corrupted batches, API prediction log",
    start_date=datetime(2026, 1, 1),
    schedule=None,  # trigger by hand for the demo; "@daily" in production
    catchup=False,
    params={"retrain_on_drift": Param(False, type="boolean",
                                      description="trigger the training DAG on an alert")},
    default_args={"owner": "hotel-mlops-team", "retries": 0},
    tags=["mlops", "hotel", "monitoring", "evidently"],
) as dag:
    tasks = [monitor(task_id, scenario) for task_id, scenario in SCENARIOS]
    tasks += [validate_api(task_id, corruption) for task_id, corruption in VALIDATIONS]
    check = ShortCircuitOperator(
        task_id="check_production_drift",
        python_callable=production_alert,
        trigger_rule="all_done",  # still check the log if the API was down for validation
    )
    retrain = TriggerDagRunOperator(task_id="trigger_retraining",
                                    trigger_dag_id="hotel_cancellation_pipeline")

    # One at a time: the Evidently reports on ~50k rows each use a lot of memory.
    for upstream, downstream in zip(tasks, tasks[1:], strict=False):
        upstream >> downstream
    tasks[-1] >> check >> retrain
