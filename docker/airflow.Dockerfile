# Airflow + a separate Python environment for the project code (src/).
# The DAG runs every step with /opt/airflow/ml-venv/bin/python, so the ML libraries
# (FLAML, LightGBM, XGBoost, MLflow, ...) never clash with Airflow's own packages.
FROM apache/airflow:2.10.5-python3.11

USER root
# LightGBM and XGBoost need the OpenMP runtime. Liberation Sans (same letter widths as
# Arial) keeps charts drawn in the container looking like the ones drawn on a Mac.
# git lets MLflow and src/train.py record which commit trained each model.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 fonts-liberation git \
    && rm -rf /var/lib/apt/lists/*
USER airflow
# The repo is mounted from the host (another user id), so tell git it is safe to read.
RUN git config --global --add safe.directory /opt/airflow/project

COPY requirements.txt requirements-api.txt requirements-monitoring.txt /tmp/
# requirements-monitoring.txt = training libraries + FastAPI (the monitor reuses the API
# schema) + Evidently.
# PIP_USER=false: the Airflow image installs with --user by default, which a venv refuses.
RUN python -m venv /opt/airflow/ml-venv \
    && PIP_USER=false /opt/airflow/ml-venv/bin/pip install --no-cache-dir --upgrade pip \
    && PIP_USER=false /opt/airflow/ml-venv/bin/pip install --no-cache-dir -r /tmp/requirements-monitoring.txt
