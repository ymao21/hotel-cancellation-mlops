"""FastAPI service: predict whether a hotel booking will be canceled.

Loads the registered model `models:/hotel_cancel_model@champion` from MLflow (the one the
`register` pipeline step promoted) and serves it over HTTP.

Run locally (after `python -m src.pipeline` has registered a model):
    uvicorn src.api:app --reload --port 8000        # docs at http://localhost:8000/docs
Run in Docker (with the MLflow server from docker-compose):
    docker compose up -d --build api                # http://localhost:8000/docs

Endpoints
    GET  /health          liveness + whether a model is loaded
    GET  /model           which model version is being served (registry version + semantic
                          version, e.g. 1.0.0, from the version's `semver` tag)
    POST /predict         one booking  -> cancel probability + yes/no
    POST /predict/batch   up to 1,000 bookings
    POST /model/reload    re-load the champion (e.g. after Airflow registers a new version)

Environment variables
    MODEL_URI            override the model to serve (default models:/<name>@<alias>)
    MLFLOW_TRACKING_URI  MLflow store (default: training.tracking_uri in the config)
    PREDICTION_LOG       if set, every request + prediction is appended to this JSONL file
                         (input for drift monitoring with Evidently)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import load_config
from src.data import MONTHS, engineer_features
from src.features import get_feature_lists
from src.train import tracking_uri

logger = logging.getLogger(__name__)

Month = Literal[
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]
MAX_BATCH = 1000


# --------------------------------------------------------------------------- #
# Request / response schemas (Pydantic validates every request)
# --------------------------------------------------------------------------- #
class Booking(BaseModel):
    """One reservation, with the fields known at booking time (raw Kaggle column names).

    Columns only known after the outcome (reservation_status, assigned_room_type, ...)
    are not accepted: the model never uses them.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "hotel": "City Hotel", "lead_time": 120, "arrival_date_year": 2017,
                "arrival_date_month": "July", "arrival_date_week_number": 27,
                "arrival_date_day_of_month": 3, "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 3, "adults": 2, "children": 0, "babies": 0,
                "meal": "BB", "country": "PRT", "market_segment": "Online TA",
                "distribution_channel": "TA/TO", "is_repeated_guest": 0,
                "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
                "reserved_room_type": "A", "booking_changes": 0,
                "deposit_type": "No Deposit", "agent": 9, "company": None,
                "days_in_waiting_list": 0, "customer_type": "Transient", "adr": 110.5,
                "total_of_special_requests": 1,
            }
        },
    )

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=1000, description="Days between booking and arrival")
    arrival_date_year: int = Field(ge=2000, le=2100)
    arrival_date_month: Month
    arrival_date_week_number: int = Field(ge=1, le=53)
    arrival_date_day_of_month: int = Field(ge=1, le=31)
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=0, le=60)
    children: int = Field(0, ge=0, le=20)
    babies: int = Field(0, ge=0, le=20)
    meal: Literal["BB", "HB", "FB", "SC", "Undefined"] = "BB"
    country: str | None = Field(None, max_length=3, description="ISO-3 code, e.g. PRT")
    market_segment: str = Field(min_length=1)
    distribution_channel: str = Field(min_length=1)
    is_repeated_guest: Literal[0, 1] = 0
    previous_cancellations: int = Field(0, ge=0)
    previous_bookings_not_canceled: int = Field(0, ge=0)
    reserved_room_type: str = Field(min_length=1, max_length=2)
    booking_changes: int = Field(0, ge=0)
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"]
    agent: float | None = Field(None, description="Travel agent ID (null = none)")
    company: float | None = Field(None, description="Company ID (null = none)")
    days_in_waiting_list: int = Field(0, ge=0)
    customer_type: Literal["Transient", "Transient-Party", "Contract", "Group"]
    adr: float = Field(ge=0, le=5000, description="Average daily rate")
    total_of_special_requests: int = Field(0, ge=0, le=10)

    @model_validator(mode="after")
    def _check_consistency(self) -> Booking:
        # Same rules the cleaning step applies to the training data.
        if self.adults + self.children + self.babies == 0:
            raise ValueError("a booking needs at least one guest")
        try:
            date(self.arrival_date_year, MONTHS[self.arrival_date_month],
                 self.arrival_date_day_of_month)
        except ValueError as e:
            raise ValueError(f"invalid arrival date: {e}") from e
        return self


class Prediction(BaseModel):
    cancel_probability: float = Field(description="P(is_canceled = 1)")
    will_cancel: bool = Field(description="cancel_probability >= threshold")
    threshold: float
    model_version: str | None


class BatchRequest(BaseModel):
    bookings: list[Booking] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


# --------------------------------------------------------------------------- #
# Booking -> model input (the same steps as src/data.clean)
# --------------------------------------------------------------------------- #
def bookings_to_frame(bookings: list[Booking], cfg: dict) -> pd.DataFrame:
    """Turn validated bookings into the feature columns the model was trained on."""
    df = pd.DataFrame([b.model_dump() for b in bookings])
    df["country"] = df["country"].fillna("Unknown")
    df["meal"] = df["meal"].replace("Undefined", "SC")
    for col in ("agent", "company"):
        df[f"has_{col}"] = df[col].notna().astype(int)
    df = engineer_features(df)
    num, cat = get_feature_lists(cfg)
    return df[num + cat]


def _match_signature(X: pd.DataFrame, model) -> pd.DataFrame:
    """Cast columns to the dtypes in the model's MLflow signature (int vs float)."""
    schema = model.metadata.get_input_schema() if model.metadata else None
    if schema is None or not schema.has_input_names():
        return X
    X = X[schema.input_names()].copy()
    for name, dtype in zip(schema.input_names(), schema.pandas_types(), strict=True):
        X[name] = X[name].astype(dtype)
    return X


# --------------------------------------------------------------------------- #
# Model holder
# --------------------------------------------------------------------------- #
class ModelService:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        t = cfg["training"]
        self.model_uri = os.environ.get(
            "MODEL_URI", f"models:/{t['registered_model_name']}@{t['model_alias']}")
        self.threshold = float(cfg["metric"]["threshold"])
        self.model = None
        self.version: str | None = None
        self.semver: str | None = None
        self.loaded_at: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        log = os.environ.get("PREDICTION_LOG")
        self.prediction_log = Path(log) if log else None

    def load(self) -> None:
        """Load the model. On failure keep the old model (if any) and remember the error."""
        uri = tracking_uri(self.cfg)
        mlflow.set_tracking_uri(uri)
        try:
            model = mlflow.pyfunc.load_model(self.model_uri)
        except Exception as e:  # registry empty, server down, ...
            self.error = f"{type(e).__name__}: {e}"
            logger.warning("Could not load %s from %s: %s", self.model_uri, uri, self.error)
            return
        version = semver = None
        if self.model_uri.startswith("models:/") and "@" in self.model_uri:
            name, alias = self.model_uri[len("models:/"):].split("@", 1)
            try:
                mv = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
                version, semver = str(mv.version), (mv.tags or {}).get("semver")
            except Exception:  # noqa: BLE001 - version is only informational
                pass
        with self._lock:
            self.model, self.version, self.semver, self.error = model, version, semver, None
            self.loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        logger.info("Serving %s (version %s, v%s)", self.model_uri, version, semver)

    def predict(self, bookings: list[Booking]) -> list[Prediction]:
        with self._lock:
            model, version = self.model, self.version
        if model is None:
            raise HTTPException(503, detail=f"No model loaded ({self.error}). Train and "
                                "register one with `python -m src.pipeline`, then POST "
                                "/model/reload.")
        X = _match_signature(bookings_to_frame(bookings, self.cfg), model)
        proba = np.asarray(model.predict(X))
        p_cancel = proba[:, 1] if proba.ndim == 2 else proba
        preds = [Prediction(cancel_probability=round(float(p), 6),
                            will_cancel=bool(p >= self.threshold),
                            threshold=self.threshold, model_version=version)
                 for p in p_cancel]
        self._log(bookings, preds)
        return preds

    def _log(self, bookings: list[Booking], preds: list[Prediction]) -> None:
        if self.prediction_log is None:
            return
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.prediction_log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.prediction_log, "a") as f:
            for b, p in zip(bookings, preds, strict=True):
                f.write(json.dumps({"timestamp": ts, **b.model_dump(), **p.model_dump()}) + "\n")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def create_app(cfg: dict | None = None) -> FastAPI:
    service = ModelService(cfg or load_config())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        service.load()  # the API still starts without a model; /health says so
        yield

    app = FastAPI(
        title="Hotel cancellation API",
        description="Probability that a hotel booking will be canceled.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": service.model is not None}

    @app.get("/model")
    def model_info() -> dict:
        return {"model_uri": service.model_uri, "version": service.version,
                "semantic_version": service.semver,
                "loaded": service.model is not None, "loaded_at": service.loaded_at,
                "threshold": service.threshold, "error": service.error}

    @app.post("/model/reload")
    def reload() -> dict:
        service.load()
        if service.model is None:
            raise HTTPException(503, detail=service.error)
        return model_info()

    @app.post("/predict", response_model=Prediction)
    def predict(booking: Booking) -> Prediction:
        return service.predict([booking])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(req: BatchRequest) -> BatchResponse:
        return BatchResponse(predictions=service.predict(req.bookings))

    return app


app = create_app()
