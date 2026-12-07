"""FastAPI service tests: request validation, and predictions from a registered model.

A small model is trained and registered once on synthetic data (no Kaggle file needed).
"""

from __future__ import annotations

import json

import pytest
import yaml
from fastapi.testclient import TestClient

from src.api import Booking, bookings_to_frame, create_app
from src.features import get_feature_lists
from tests.conftest import make_synthetic_bookings

EXAMPLE = Booking.model_config["json_schema_extra"]["example"]


def _project_cfg(root, base_cfg: dict) -> dict:
    raw = root / "data/raw/hotel_bookings.csv"
    raw.parent.mkdir(parents=True)
    make_synthetic_bookings().to_csv(raw, index=False)
    cfg = dict(base_cfg)
    cfg["paths"] = {
        "raw_data": str(raw),
        "clean_data": str(root / "data/processed/clean.csv"),
        "train": str(root / "data/processed/train.csv"),
        "test": str(root / "data/processed/test.csv"),
        "reports_dir": str(root / "reports"),
        "figures_dir": str(root / "reports/figures"),
        "metrics_dir": str(root / "reports/metrics"),
        "mlflow_artifacts": str(root / "mlartifacts"),
    }
    cfg["training"] = {
        **cfg["training"],
        "tracking_uri": f"sqlite:///{root / 'mlflow.db'}",
        "require_beat_baseline": False,
        "permutation_repeats": 1,
        "automl": {**cfg["training"]["automl"], "time_budget_s": 4, "n_splits": 3,
                   "estimators": ["lgbm", "lrl1"]},
    }
    return cfg


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Run the pipeline (minus EDA) once and return (cfg, prediction log path)."""
    from src.config import DEFAULT_CONFIG
    from src.pipeline import run_all

    root = tmp_path_factory.mktemp("api_project")
    cfg = _project_cfg(root, yaml.safe_load(DEFAULT_CONFIG.read_text()))
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("MLFLOW_TRACKING_URI", raising=False)
        run_all(str(cfg_path), ["validate", "clean", "split", "baseline", "automl", "train",
                                "evaluate", "register"])
    return cfg, root / "predictions.jsonl"


@pytest.fixture
def client(trained, monkeypatch):
    cfg, log = trained
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MODEL_URI", raising=False)
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    with TestClient(create_app(cfg)) as c:  # `with` runs startup -> loads the model
        yield c


@pytest.fixture
def client_no_model(tmp_path, cfg, monkeypatch):
    """An app whose MLflow registry is empty."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("PREDICTION_LOG", raising=False)
    cfg = {**cfg, "training": {**cfg["training"],
                               "tracking_uri": f"sqlite:///{tmp_path / 'empty.db'}"}}
    with TestClient(create_app(cfg)) as c:
        yield c


# --------------------------------------------------------------------------- #
# Feature preparation (must match training)
# --------------------------------------------------------------------------- #
def test_bookings_to_frame_has_model_features(cfg):
    X = bookings_to_frame([Booking(**EXAMPLE)], cfg)
    num, cat = get_feature_lists(cfg)
    assert list(X.columns) == num + cat
    row = X.iloc[0]
    assert row["total_nights"] == 4 and row["total_guests"] == 2
    assert row["arrival_month_num"] == 7 and row["arrival_weekday"] == "Monday"
    assert row["has_agent"] == 1 and row["has_company"] == 0


def test_bookings_to_frame_recodes_like_cleaning(cfg):
    X = bookings_to_frame([Booking(**{**EXAMPLE, "meal": "Undefined", "country": None})], cfg)
    assert X.iloc[0]["meal"] == "SC" and X.iloc[0]["country"] == "Unknown"


# --------------------------------------------------------------------------- #
# Validation (Pydantic -> 422), no model needed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("change", [
    {"lead_time": -1},                                     # negative
    {"arrival_date_month": "Juli"},                        # not a month
    {"deposit_type": "Free"},                              # unknown category
    {"adults": 0, "children": 0, "babies": 0},             # no guests
    {"arrival_date_month": "February", "arrival_date_day_of_month": 30},  # no such date
    {"reservation_status": "Canceled"},                    # leakage column -> rejected
])
def test_predict_rejects_bad_input(client_no_model, change):
    r = client_no_model.post("/predict", json={**EXAMPLE, **change})
    assert r.status_code == 422


def test_predict_rejects_missing_field(client_no_model):
    body = {k: v for k, v in EXAMPLE.items() if k != "lead_time"}
    assert client_no_model.post("/predict", json=body).status_code == 422


def test_no_model_gives_503(client_no_model):
    assert client_no_model.get("/health").json() == {"status": "ok", "model_loaded": False}
    assert client_no_model.post("/predict", json=EXAMPLE).status_code == 503


# --------------------------------------------------------------------------- #
# Predictions from the registered champion
# --------------------------------------------------------------------------- #
def test_health_and_model_info(client):
    assert client.get("/health").json()["model_loaded"] is True
    info = client.get("/model").json()
    assert info["model_uri"] == "models:/hotel_cancel_model@champion"
    assert info["version"] == "1"
    assert info["semantic_version"] == "1.0.0"


def test_predict_one(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["cancel_probability"] <= 1
    assert body["will_cancel"] == (body["cancel_probability"] >= body["threshold"])
    assert body["model_version"] == "1"


def test_predict_batch_and_signal(client):
    # The synthetic data is built so that long lead times + non-refundable deposits cancel.
    low = {**EXAMPLE, "lead_time": 0, "deposit_type": "No Deposit"}
    high = {**EXAMPLE, "lead_time": 399, "deposit_type": "Non Refund"}
    r = client.post("/predict/batch", json={"bookings": [low, high]})
    assert r.status_code == 200, r.text
    p_low, p_high = (p["cancel_probability"] for p in r.json()["predictions"])
    assert p_high > p_low


def test_batch_size_limits(client):
    assert client.post("/predict/batch", json={"bookings": []}).status_code == 422


def test_predictions_are_logged(client, trained):
    _, log = trained
    client.post("/predict", json=EXAMPLE)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["lead_time"] == EXAMPLE["lead_time"] and "cancel_probability" in last


def test_reload(client):
    r = client.post("/model/reload")
    assert r.status_code == 200 and r.json()["loaded"] is True
