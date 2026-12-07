"""Data, prediction and performance monitoring with Evidently.

Implements the drift simulation from the project proposal: replay clean later bookings,
then corrupted batches (out-of-range lead time and ADR, swapped columns, unseen
categories, dropped fields). Every scenario compares a *reference* dataset with a
*current* one:

    test            reference = train, current = test          control: expect no drift
    time            reference = arrivals before monitoring.time_cutoff (2017-04-01),
                    current = arrivals from it                 real drift over time
    out_of_range    current = later bookings with impossible lead times and prices
    swapped         current = later bookings with lead_time<->adr and
                    market_segment<->distribution_channel swapped
    unseen          current = later bookings with categories the model never saw
    dropped         current = later bookings with a field left out
    random_values   current = later bookings with random (valid) lead_time and adr
    log             current = the API prediction log (PREDICTION_LOG): the production check

Validation through the deployed API (`validate` command): the test set, clean or with 2+
features changed, is sent to the running API; metrics come from the API's own predictions and
are compared with the baseline (the evaluate step's test metrics), with drift checked against
the training data. Every run is also added to a local Evidently dashboard (`dashboard` command).

Corrupted bookings go through two layers, the same as in production:
    1. the API's Pydantic schema (src.api.Booking) rejects what it can (422 in the API);
    2. Evidently checks what got through for drift. Corruption that passes validation
       (a string category it has never seen, a missing field with a default, swapped
       values that are still in range) can only be caught here.

Three kinds of drift, plus quality:
    data drift          the model features (Evidently DataDriftPreset)
    prediction drift    `cancel_probability`, if the champion can be loaded from MLflow
    target drift        `is_canceled`, where both datasets have labels
    classification      Evidently ClassificationPreset (+ PR-AUC) on labelled current data the
    quality             champion never trained on, against the champion's CV ROC-AUC. For the
                        `time` scenario that needs a champion trained with split.method: time
                        and split.time_cutoff <= monitoring.time_cutoff.

Outputs per scenario
    reports/monitoring/drift_<scenario>.html     Evidently drift report (open in a browser)
    reports/monitoring/quality_<scenario>.html   Evidently classification report, if labelled
    reports/metrics/monitoring/<scenario>.json   verdict, drifted columns, validation counts
    reports/monitoring_summary.md                one table for all scenarios (for the slides)
    MLflow run `monitoring_<scenario>` (tag step=monitoring) with metrics + the HTML report

Run from the project root (after `python -m src.pipeline`):
    python -m src.monitoring --scenario all
    python -m src.monitoring replay --source time --n 1000           # live demo: fill the
    python -m src.monitoring replay --source time --corrupt unseen   #   API prediction log
    python -m src.monitoring --scenario log
    python -m src.monitoring validate                            # clean test set via the API
    python -m src.monitoring validate --corrupt random_values    # changed test set via the API
    python -m src.monitoring dashboard                           # then: evidently ui ...
"""

from __future__ import annotations

import argparse
import json
import logging
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.data import load_processed, save_json
from src.features import get_feature_lists

logger = logging.getLogger(__name__)

CORRUPTIONS = ["out_of_range", "swapped", "unseen", "dropped", "random_values"]
SCENARIOS = ["test", "time", *CORRUPTIONS, "log"]
PREDICTION_COL = "cancel_probability"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def monitoring_config(cfg: dict) -> dict:
    """The `monitoring` section of the config, with defaults."""
    m = dict(cfg.get("monitoring") or {})
    m.setdefault("prediction_log", "logs/api/predictions.jsonl")
    m.setdefault("time_cutoff", "2017-04-01")  # = split.time_cutoff in the time-split experiment
    m.setdefault("drift_share", 0.5)
    m.setdefault("num_method", None)
    m.setdefault("cat_method", None)
    m.setdefault("min_rows", 100)
    m.setdefault("corrupt_share", 0.5)
    m.setdefault("max_roc_auc_drop", 0.05)        # alert if ROC-AUC falls this far below CV
    m.setdefault("min_target_rate_change", 0.02)  # target drift needs a 2-point rate change
    m.setdefault("validate_share", 1.0)           # validate: change every test booking
    m.setdefault("dashboard", True)               # add every run to the Evidently dashboard
    m.setdefault("workspace", "monitoring_workspace")
    return m


def monitoring_dirs(cfg: dict) -> tuple[Path, Path]:
    """(HTML report dir, JSON results dir)."""
    return (resolve_path(cfg, "reports_dir") / "monitoring",
            resolve_path(cfg, "metrics_dir") / "monitoring")


def _project_path(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- #
# Clean rows <-> API bookings
# --------------------------------------------------------------------------- #
def to_api_payload(df: pd.DataFrame) -> list[dict]:
    """Clean rows -> the raw booking fields the API accepts (one dict per booking)."""
    from src.api import Booking

    fields = list(Booking.model_fields)
    out = []
    for r in df.to_dict("records"):
        b = {k: r[k] for k in fields if k in r}
        b["agent"] = 1.0 if r.get("has_agent") else None      # the model only uses has_agent
        b["company"] = 1.0 if r.get("has_company") else None
        b["country"] = None if r.get("country") in (None, "Unknown") else r["country"]
        out.append({k: (v.item() if isinstance(v, np.generic) else v) for k, v in b.items()})
    return out


def validate_bookings(payload: list[dict], cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Run bookings through the API schema. Returns (features of accepted rows, counts)."""
    from pydantic import ValidationError

    from src.api import Booking, bookings_to_frame

    accepted, reasons = [], Counter()
    for b in payload:
        try:
            accepted.append(Booking(**b))
        except ValidationError as e:
            err = e.errors()[0]
            field = ".".join(str(x) for x in err["loc"]) or "booking"
            reasons[f"{field}: {err['type']}"] += 1
    X = bookings_to_frame(accepted, cfg) if accepted else pd.DataFrame()
    counts = {"sent": len(payload), "accepted": len(accepted),
              "rejected": len(payload) - len(accepted),
              "rejection_reasons": dict(reasons.most_common())}
    return X, counts


# --------------------------------------------------------------------------- #
# Corruptions (proposal: "corrupted batches")
# --------------------------------------------------------------------------- #
def corrupt(payload: list[dict], kind: str, share: float, seed: int = 0) -> list[dict]:
    """Corrupt `share` of the bookings: the four ways from the proposal, or random values."""
    if kind not in CORRUPTIONS:
        raise ValueError(f"Unknown corruption {kind!r}, choose from {CORRUPTIONS}")
    rng = np.random.default_rng(seed)
    out = []
    for b in payload:
        b = dict(b)
        if rng.random() < share:
            if kind == "out_of_range":
                # Some exceed the API limits (lead_time 1000, adr 5000), some don't
                b["lead_time"] = int(rng.integers(600, 1600))
                b["adr"] = round(float(rng.uniform(800, 8000)), 2)
            elif kind == "swapped":
                # A feed with columns in the wrong order
                b["lead_time"], b["adr"] = b["adr"], b["lead_time"]
                b["market_segment"], b["distribution_channel"] = (
                    b["distribution_channel"], b["market_segment"])
            elif kind == "unseen":
                field, value = [("market_segment", "Metasearch"), ("reserved_room_type", "Z"),
                                ("country", "XXX"), ("deposit_type", "Prepaid")][
                    rng.integers(4)]
                b[field] = value
            elif kind == "dropped":  # some fields have defaults in the API, some are required
                b.pop(["children", "meal", "total_of_special_requests", "adr",
                       "deposit_type"][rng.integers(5)], None)
            else:  # random_values: plausible, schema-valid numbers that carry no information
                b["lead_time"] = int(rng.integers(0, 738))       # training range: 0-737 days
                b["adr"] = round(float(rng.uniform(0, 510)), 2)  # training range: about 0-510
        out.append(b)
    return out


# --------------------------------------------------------------------------- #
# Datasets for each scenario
# --------------------------------------------------------------------------- #
def _time_split(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    df = load_processed(resolve_path(cfg, "clean_data"))
    cutoff = pd.Timestamp(monitoring_config(cfg)["time_cutoff"])
    ref = df[df["arrival_date"] < cutoff].reset_index(drop=True)
    cur = df[df["arrival_date"] >= cutoff].reset_index(drop=True)
    return ref, cur, cutoff


def load_prediction_log(path: Path, cfg: dict) -> pd.DataFrame:
    """Read the API's JSONL log and rebuild the features exactly as the API did."""
    from src.api import Booking, bookings_to_frame

    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return pd.DataFrame()
    fields = set(Booking.model_fields)
    X = bookings_to_frame([Booking(**{k: v for k, v in r.items() if k in fields})
                           for r in rows], cfg)
    X[PREDICTION_COL] = [r.get(PREDICTION_COL) for r in rows]
    X["timestamp"] = pd.to_datetime([r.get("timestamp") for r in rows], utc=True)
    X["model_version"] = [str(r.get("model_version")) for r in rows]
    return X


def build_datasets(cfg: dict, scenario: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (reference, current, info) for one scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}, choose from {SCENARIOS}")
    m = monitoring_config(cfg)
    trained_on_past_only = (cfg["split"].get("method") == "time" and
                            pd.Timestamp(cfg["split"]["time_cutoff"]) <=
                            pd.Timestamp(m["time_cutoff"]))
    info: dict = {"scenario": scenario}

    if scenario == "test":
        ref = load_processed(resolve_path(cfg, "train"))
        cur = load_processed(resolve_path(cfg, "test"))
        info.update(reference="train set", current="test set (unchanged)",
                    labels_unseen_by_model=True)
        return ref, cur, info

    ref, cur, cutoff = _time_split(cfg)
    info["reference"] = f"arrivals before {cutoff.date()}"
    if scenario == "time":
        info.update(current=f"arrivals from {cutoff.date()} (clean)",
                    labels_unseen_by_model=trained_on_past_only)
        return ref, cur, info

    if scenario == "log":
        log_path = _project_path(m["prediction_log"])
        cur = load_prediction_log(log_path, cfg)
        info.update(current=f"API prediction log ({log_path.name})",
                    labels_unseen_by_model=False)
        if not cur.empty:
            info["log_window"] = [str(cur["timestamp"].min()), str(cur["timestamp"].max())]
            info["model_versions"] = sorted(set(cur["model_version"]))
        return ref, cur, info

    # Corruption scenarios: 2017 bookings -> corrupted -> API schema -> what got through
    payload = corrupt(to_api_payload(cur), scenario, m["corrupt_share"],
                      cfg["project"]["random_seed"])
    X, counts = validate_bookings(payload, cfg)
    info.update(current=f"arrivals from {cutoff.date()}, {m['corrupt_share']:.0%} "
                f"corrupted ({scenario})", validation=counts, labels_unseen_by_model=False,
                clean_current=cur)  # to separate the corruption from normal 2017 drift
    return ref, X, info


# --------------------------------------------------------------------------- #
# Model scoring (prediction drift + performance)
# --------------------------------------------------------------------------- #
def load_champion(cfg: dict):
    """The registered @champion model, or None if there isn't one."""
    import mlflow

    from src.train import tracking_uri

    t = cfg["training"]
    uri = f"models:/{t['registered_model_name']}@{t['model_alias']}"
    mlflow.set_tracking_uri(tracking_uri(cfg))
    try:
        return mlflow.pyfunc.load_model(uri)
    except Exception as e:  # noqa: BLE001 - no model yet is a normal state
        logger.warning("No champion model (%s): monitoring features only", e)
        return None


def score(model, df: pd.DataFrame, cfg: dict) -> np.ndarray:
    from src.api import _match_signature

    num, cat = get_feature_lists(cfg)
    proba = np.asarray(model.predict(_match_signature(df[num + cat], model)))
    return proba[:, 1] if proba.ndim == 2 else proba


# --------------------------------------------------------------------------- #
# Drift (Evidently)
# --------------------------------------------------------------------------- #
# Evidently methods that return a distance (drift if value >= threshold). Every other method
# is a statistical test returning a p-value (drift if value < threshold). Their names vary
# ("K-S p_value", "chi-square p_value", but just "z" for the Z-test), so match the distances.
DISTANCE_METHODS = ("distance", "psi", "kl_div", "hellinger", "energy")


def _is_p_value(method: str) -> bool:
    return not any(d in method.lower() for d in DISTANCE_METHODS)


def _drifted(method: str, value: float, threshold: float) -> bool:
    """Evidently returns a p-value for statistical tests and a distance otherwise."""
    return value < threshold if _is_p_value(method) else value >= threshold


def _strength(c: dict) -> float:
    """How far past its threshold a column is (> 1 = drifted), for sorting."""
    if _is_p_value(c["method"]):
        return c["threshold"] / max(c["value"], 1e-300)
    return c["value"] / c["threshold"]


def run_drift(ref: pd.DataFrame, cur: pd.DataFrame, cfg: dict,
              html_path: Path | None = None, scenario: str | None = None) -> dict:
    """Evidently DataDriftPreset on the model features, plus the prediction (prediction drift)
    and the target (target drift) when both datasets have them."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    m = monitoring_config(cfg)
    num, cat = get_feature_lists(cfg)
    num = [c for c in num if c in ref and c in cur]
    cat = [c for c in cat if c in ref and c in cur]
    if PREDICTION_COL in ref and PREDICTION_COL in cur:
        num.append(PREDICTION_COL)
    target = cfg["target"]
    if target in ref and target in cur:  # target drift: has the cancel rate itself changed?
        cat.append(target)
    cols = num + cat
    definition = DataDefinition(numerical_columns=num, categorical_columns=cat)
    # The target is yes/no: Jensen-Shannon barely moves for two categories (a 25% -> 35%
    # cancel rate scores ~0.07 < 0.1), so it gets a Z-test for two proportions instead.
    per_column = {target: "z"} if target in cat else None
    result = Report([DataDriftPreset(drift_share=m["drift_share"], num_method=m["num_method"],
                                     cat_method=m["cat_method"],
                                     per_column_method=per_column)],
                    tags=[scenario] if scenario else None).run(
        Dataset.from_pandas(cur[cols].copy(), data_definition=definition),
        Dataset.from_pandas(ref[cols].copy(), data_definition=definition),
    )
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html_path))
    if scenario:
        save_to_dashboard(cfg, result, scenario)

    columns = []
    for metric in result.dict()["metrics"]:
        conf = metric["config"]
        if conf["type"].endswith("ValueDrift"):
            value = float(metric["value"])
            columns.append({"column": conf["column"], "method": conf["method"],
                            "threshold": conf["threshold"], "value": round(value, 6),
                            "drifted": _drifted(conf["method"], value, conf["threshold"])})
    columns.sort(key=_strength, reverse=True)
    features = [c for c in columns if c["column"] not in (PREDICTION_COL, target)]
    pred = next((c for c in columns if c["column"] == PREDICTION_COL), None)
    tgt = next((c for c in columns if c["column"] == target), None)
    n_drifted = sum(c["drifted"] for c in features)
    share = n_drifted / max(len(features), 1)
    return {
        "n_columns": len(features),
        "n_drifted": int(n_drifted),
        "drift_share": round(share, 4),
        "dataset_drift": bool(share >= m["drift_share"]),
        "prediction_drift": pred["drifted"] if pred else None,
        # Statistically real (Z-test) AND big enough to matter (rate change >= threshold)
        "target_drift": (bool(tgt["drifted"] and abs(cur[target].mean() - ref[target].mean())
                              >= m["min_target_rate_change"]) if tgt else None),
        "drifted_columns": [c["column"] for c in features if c["drifted"]],
        "columns": columns,
    }


def champion_cv_roc_auc(cfg: dict) -> float | None:
    """The champion's cross-validated ROC-AUC (from its MLflow training run): its expected
    performance, measured only on data from before the cutoff."""
    import mlflow

    t = cfg["training"]
    try:
        client = mlflow.MlflowClient()
        mv = client.get_model_version_by_alias(t["registered_model_name"], t["model_alias"])
        value = client.get_run(mv.run_id).data.metrics.get("cv_roc_auc")
        return round(float(value), 4) if value is not None else None
    except Exception:  # noqa: BLE001 - informational only
        return None


def run_quality(cur: pd.DataFrame, cfg: dict, html_path: Path | None = None,
                scenario: str | None = None) -> dict:
    """Evidently ClassificationPreset on labelled current data (classification quality).

    PR-AUC (the proposal's primary metric) is not in the preset, so it comes from the
    project's own metric code (src.metrics), computed on the same predictions.
    """
    from evidently import BinaryClassification, DataDefinition, Dataset, Report
    from evidently.presets import ClassificationPreset

    from src.metrics import compute_metrics

    target, threshold = cfg["target"], cfg["metric"]["threshold"]
    df = cur[[target, PREDICTION_COL]].copy()
    df[target] = df[target].astype(int)
    definition = DataDefinition(
        numerical_columns=[PREDICTION_COL], categorical_columns=[target],
        classification=[BinaryClassification(target=target, prediction_probas=PREDICTION_COL,
                                             pos_label=1)])
    result = Report([ClassificationPreset(probas_threshold=threshold)],
                    tags=[scenario] if scenario else None).run(
        Dataset.from_pandas(df, data_definition=definition), None)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html_path))
    if scenario:
        save_to_dashboard(cfg, result, scenario)
    names = {"Accuracy": "accuracy", "Precision": "precision", "Recall": "recall",
             "F1Score": "f1", "RocAuc": "roc_auc", "LogLoss": "log_loss"}
    out = {}
    for metric in result.dict()["metrics"]:
        key = names.get(metric["metric_name"].split("(")[0])
        if key and not isinstance(metric["value"], dict):
            out[key] = round(float(metric["value"]), 4)
    out["pr_auc"] = round(compute_metrics(df[target], df[PREDICTION_COL], threshold)["pr_auc"], 4)
    return out


def monitor(cfg: dict, scenario: str, use_model: bool = True, log_mlflow: bool = True) -> dict:
    """Run one scenario end to end; save its HTML report, JSON and MLflow run."""
    m = monitoring_config(cfg)
    ref, cur, info = build_datasets(cfg, scenario)
    clean_current = info.pop("clean_current", None)
    html_dir, json_dir = monitoring_dirs(cfg)
    out = {**info, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "reference_rows": int(len(ref)), "current_rows": int(len(cur))}

    if len(cur) < m["min_rows"]:
        out.update(status="not_enough_data",
                   message=f"only {len(cur)} current rows (min_rows = {m['min_rows']})")
        logger.warning("%s: %s", scenario, out["message"])
        save_json(out, json_dir / f"{scenario}.json")
        return out

    target, threshold = cfg["target"], cfg["metric"]["threshold"]
    model = load_champion(cfg) if use_model else None
    if model is not None:
        ref = ref.assign(**{PREDICTION_COL: score(model, ref, cfg)})
        if PREDICTION_COL not in cur:
            cur = cur.assign(**{PREDICTION_COL: score(model, cur, cfg)})
        out["mean_cancel_probability"] = {
            "reference": round(float(ref[PREDICTION_COL].mean()), 4),
            "current": round(float(cur[PREDICTION_COL].mean()), 4)}
        out["predicted_cancel_rate"] = {
            "reference": round(float((ref[PREDICTION_COL] >= threshold).mean()), 4),
            "current": round(float((cur[PREDICTION_COL] >= threshold).mean()), 4)}
        if info.get("labels_unseen_by_model") and target in cur and cur[target].nunique() == 2:
            quality_path = html_dir / f"quality_{scenario}.html"
            out["current_performance"] = run_quality(cur, cfg, quality_path, scenario)
            out["quality_report"] = str(quality_path)
            cv = champion_cv_roc_auc(cfg)
            if cv is not None:
                out["champion_cv_roc_auc"] = cv
                out["roc_auc_drop"] = round(cv - out["current_performance"]["roc_auc"], 4)
    if target in ref and target in cur:
        out["actual_cancel_rate"] = {"reference": round(float(ref[target].mean()), 4),
                                     "current": round(float(cur[target].mean()), 4)}

    html_path = html_dir / f"drift_{scenario}.html"
    out.update(run_drift(ref, cur, cfg, html_path, scenario), status="ok", report=str(html_path))
    if clean_current is not None:
        # Same period, clean vs corrupted: what the corruption alone changed
        vs = run_drift(clean_current, cur.drop(columns=[PREDICTION_COL], errors="ignore"), cfg)
        out["vs_clean_current"] = {k: vs[k] for k in ("n_drifted", "drifted_columns")}
    out["performance_drop"] = (out["roc_auc_drop"] >= m["max_roc_auc_drop"]
                               if "roc_auc_drop" in out else None)
    out["alert"] = bool(out["dataset_drift"] or out["prediction_drift"] or out["target_drift"]
                        or out["performance_drop"]
                        or out.get("validation", {}).get("rejected", 0) > 0
                        or bool(out.get("vs_clean_current", {}).get("n_drifted")))
    save_json(out, json_dir / f"{scenario}.json")
    logger.info("%s: %d/%d features drifted (%.0f%%), dataset drift=%s, alert=%s", scenario,
                out["n_drifted"], out["n_columns"], 100 * out["drift_share"],
                out["dataset_drift"], out["alert"])
    if log_mlflow:
        log_to_mlflow(cfg, out, html_path)
    return out


def log_to_mlflow(cfg: dict, out: dict, html_path: Path) -> None:
    import mlflow

    from src.train import setup_mlflow

    setup_mlflow(cfg)
    with mlflow.start_run(run_name=f"monitoring_{out['scenario']}"):
        mlflow.set_tags({"step": "monitoring", "scenario": out["scenario"],
                         "dataset_drift": str(out["dataset_drift"]),
                         "alert": str(out["alert"])})
        mlflow.log_params({"reference": out["reference"][:250],
                           "current": out["current"][:250],
                           "drift_share_threshold": monitoring_config(cfg)["drift_share"]})
        metrics = {"n_drifted": out["n_drifted"], "drift_share": out["drift_share"],
                   "dataset_drift": int(out["dataset_drift"]),
                   "reference_rows": out["reference_rows"],
                   "current_rows": out["current_rows"]}
        for flag in ("prediction_drift", "target_drift", "performance_drop"):
            if out.get(flag) is not None:
                metrics[flag] = int(out[flag])
        if out.get("roc_auc_drop") is not None:
            metrics["roc_auc_drop"] = out["roc_auc_drop"]
            metrics["champion_cv_roc_auc"] = out["champion_cv_roc_auc"]
        for k, v in (out.get("current_performance") or out.get("api_performance") or {}).items():
            metrics[f"current_{k}"] = v
        if out.get("roc_auc_vs_baseline") is not None:
            metrics["roc_auc_vs_baseline"] = out["roc_auc_vs_baseline"]
        if "validation" in out:
            metrics["rejected_by_schema"] = out["validation"]["rejected"]
        elif "rejected" in out:
            metrics["rejected_by_schema"] = out["rejected"]
        mlflow.log_metrics(metrics)
        mlflow.log_dict({k: v for k, v in out.items() if k != "report"},
                        f"drift_{out['scenario']}.json")
        mlflow.log_artifact(str(html_path))
        if out.get("quality_report"):
            mlflow.log_artifact(out["quality_report"])


# --------------------------------------------------------------------------- #
# Evidently dashboard (a local workspace, served by `evidently ui`)
# --------------------------------------------------------------------------- #
API_PROJECT = "Hotel cancellations: deployed API"
SIM_PROJECT = "Hotel cancellations: drift simulation"
VALIDATIONS = [("validate_clean", "clean test data"),
               ("validate_random_values", "random lead_time + adr"),
               ("validate_swapped", "swapped columns")]


def workspace_dir(cfg: dict) -> Path:
    p = Path(monitoring_config(cfg)["workspace"])
    return p if p.is_absolute() else resolve_path(cfg, "reports_dir").parent / p


def _panels(project_name: str) -> list:
    from evidently.sdk.models import PanelMetric
    from evidently.sdk.panels import bar_plot_panel, counter_panel, text_panel

    def drift(column: str, **kw):
        return PanelMetric(metric="ValueDrift", metric_labels={"column": column}, **kw)

    # Evidently 0.7 draws only the first tagged series of a panel, so: one counter per
    # scenario (single tag), plus untagged trend bars that show every run in time order.
    if project_name == API_PROJECT:
        panels = [text_panel(
            title="Test data through the deployed API",
            description="Each counter is the latest run of one scenario. ROC-AUC uses the API's "
                        "own predictions. Drift scores are Wasserstein distances against the "
                        "training data: 0.1 or more is drift.")]
        for tag, label in VALIDATIONS:
            panels.append(counter_panel(title=f"ROC-AUC: {label}", size="half",
                                        values=[PanelMetric(legend="ROC-AUC", tags=[tag],
                                                            metric="RocAuc")]))
            panels.append(counter_panel(title=f"lead_time drift score: {label}", size="half",
                                        values=[drift("lead_time", legend="drift score",
                                                      tags=[tag])]))
        trend = [("ROC-AUC, every run", PanelMetric(legend="ROC-AUC", metric="RocAuc")),
                 ("lead_time drift score, every run", drift("lead_time", legend="lead_time")),
                 ("adr drift score, every run", drift("adr", legend="adr")),
                 ("Prediction drift score, every run",
                  drift(PREDICTION_COL, legend="cancel_probability"))]
    else:
        panels = [text_panel(
            title="Drift simulation",
            description="Offline scenarios in run order: test (control), time, out_of_range, "
                        "swapped, unseen, dropped, random_values, log.")]
        trend = [("Share of drifted columns, every run",
                  PanelMetric(legend="share", metric="DriftedColumnsCount",
                              metric_labels={"value_type": "share"})),
                 ("lead_time drift score, every run", drift("lead_time", legend="lead_time")),
                 ("adr drift score, every run", drift("adr", legend="adr")),
                 ("market_segment drift score, every run",
                  drift("market_segment", legend="market_segment"))]
    panels += [bar_plot_panel(title=t, values=[v], size="half") for t, v in trend]
    return panels


def _workspace(cfg: dict):
    from evidently.ui.workspace import Workspace

    path = workspace_dir(cfg)
    path.mkdir(parents=True, exist_ok=True)
    return Workspace.create(str(path))


def _project(ws, name: str):
    found = ws.search_project(name)
    if found:
        return found[0]
    project = ws.create_project(name)
    for panel in _panels(name):
        project.dashboard.add_panel(panel)
    return project


def setup_dashboard(cfg: dict, reset: bool = False) -> Path:
    """Create the two dashboard projects and their panels (reset: start them afresh)."""
    ws = _workspace(cfg)
    for name in (API_PROJECT, SIM_PROJECT):
        if reset:
            for p in ws.search_project(name):
                ws.delete_project(p.id)
        _project(ws, name)
    return workspace_dir(cfg)


def save_to_dashboard(cfg: dict, snapshot, scenario: str) -> None:
    """Add one Evidently run to the dashboard. Never breaks monitoring if it fails."""
    if not monitoring_config(cfg)["dashboard"]:
        return
    try:
        ws = _workspace(cfg)
        name = API_PROJECT if scenario.startswith("validate") or scenario == "log" else SIM_PROJECT
        ws.add_run(_project(ws, name).id, snapshot, include_data=False, name=scenario)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not add %s to the dashboard: %s", scenario, e)


# --------------------------------------------------------------------------- #
# Summary for the slides
# --------------------------------------------------------------------------- #
def write_summary(cfg: dict) -> Path:
    m = monitoring_config(cfg)
    _, json_dir = monitoring_dirs(cfg)
    lines = [
        "# Drift monitoring (Evidently)", "",
        "Each scenario compares reference data with current data. A feature drifts when "
        "Evidently's test says so (p-value < 0.05, or distance >= 0.1 for samples over 1,000 "
        f"rows); the dataset drifts when at least {m['drift_share']:.0%} of features do. "
        "Corrupted bookings first go through the API schema; only accepted ones reach "
        "Evidently.", "",
        "| Scenario | Current data | Rows (ref / cur) | Rejected by schema | Drifted features "
        "| Changed by the corruption (vs clean current) | Dataset drift | Prediction drift "
        "| Target drift | Mean P(cancel) ref -> cur |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for scenario in SCENARIOS:
        f = json_dir / f"{scenario}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        v = r.get("validation")
        rejected = f"{v['rejected']:,} of {v['sent']:,}" if v else "n/a"
        rows = f"{r['reference_rows']:,} / {r['current_rows']:,}"
        if r.get("status") != "ok":
            lines.append(f"| {scenario} | {r['current']} | {rows} | {rejected} | "
                         f"{r.get('message', '')} | | | | | |")
            continue
        p = r.get("mean_cancel_probability")
        prob = f"{p['reference']:.3f} -> {p['current']:.3f}" if p else "n/a"
        yes_no = {None: "n/a", True: "**yes**", False: "no"}
        pdrift, tdrift = yes_no[r.get("prediction_drift")], yes_no[r.get("target_drift")]
        top = ", ".join(r["drifted_columns"][:4]) + (", ..." if r["n_drifted"] > 4 else "")
        vs = r.get("vs_clean_current")
        changed = (", ".join(vs["drifted_columns"]) or "none") if vs else "n/a"
        lines.append(f"| {scenario} | {r['current']} | {rows} | {rejected} | "
                     f"{r['n_drifted']}/{r['n_columns']}{' (' + top + ')' if top else ''} | "
                     f"{changed} | {'**yes**' if r['dataset_drift'] else 'no'} | {pdrift} "
                     f"| {tdrift} | {prob} |")
    results = [json.loads((json_dir / f"{s}.json").read_text())
               for s in SCENARIOS if (json_dir / f"{s}.json").exists()]
    results = [r for r in results if r.get("current_performance")]
    if results:
        lines += ["", "Classification quality on labelled current data the champion never trained "
                  "on (Evidently ClassificationPreset; PR-AUC from src.metrics). Expected = the "
                  f"champion's CV ROC-AUC; alert if it drops by {m['max_roc_auc_drop']} or more.",
                  "", "| Scenario | Expected ROC-AUC (CV) | ROC-AUC | Drop | PR-AUC | Recall "
                  "| Precision | F1 |", "|---|---|---|---|---|---|---|---|"]
        for r in results:
            p = r["current_performance"]
            drop = r.get("roc_auc_drop")
            drop_txt = "n/a" if drop is None else (
                f"**{drop:+.3f}**" if r.get("performance_drop") else f"{drop:+.3f}")
            lines.append(f"| {r['scenario']} | {r.get('champion_cv_roc_auc', 'n/a')} | "
                         f"{p['roc_auc']} | {drop_txt} | {p['pr_auc']} | {p['recall']} | "
                         f"{p['precision']} | {p['f1']} |")
    vals = [json.loads((json_dir / f"{t}.json").read_text())
            for t, _ in VALIDATIONS if (json_dir / f"{t}.json").exists()]
    vals += [json.loads(f.read_text()) for f in sorted(json_dir.glob("validate_*.json"))
             if f.stem not in {t for t, _ in VALIDATIONS}]
    if vals:
        lines += ["", "Test data through the deployed API (metrics from the API's own predictions; "
                  "baseline = the evaluate step's validation metrics):", "",
                  "| Data | Accepted / sent | ROC-AUC (API) | Baseline | vs baseline | PR-AUC "
                  "| Recall | Drifted features | Changed columns flagged | Served = registered |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in vals:
            if r.get("status") != "ok":
                lines.append(f"| {r['current']} | {r['accepted']:,} / {r['sent']:,} | "
                             f"{r.get('message', '')} | | | | | | | |")
                continue
            p, b = r["api_performance"], r.get("baseline") or {}
            diff = r.get("served_vs_registered_max_diff")
            served = "n/a" if diff is None else ("yes" if diff < 1e-6 else f"max diff {diff}")
            flagged = ", ".join(r["changed_columns_flagged"]) or ("none" if r["changed_columns"]
                                                                   else "n/a")
            vs = r.get("roc_auc_vs_baseline")
            lines.append(f"| {r['current']} | {r['accepted']:,} / {r['sent']:,} | {p['roc_auc']} | "
                         f"{b.get('roc_auc', 'n/a')} | {'n/a' if vs is None else f'{vs:+.4f}'} | "
                         f"{p['pr_auc']} | {p['recall']} | {r['n_drifted']}/{r['n_columns']} | "
                         f"{flagged} | {served} |")
        ok = [r for r in vals if r.get("status") == "ok"]
        if ok:
            from src import model_charts  # matplotlib only when there is something to draw

            chart = model_charts.validation_comparison_chart(
                ok, resolve_path(cfg, "figures_dir") / "monitoring_before_after.png")
            lines += ["", f"Chart for the slides: `{chart.relative_to(PROJECT_ROOT)}`"
                      if chart.is_relative_to(PROJECT_ROOT) else f"Chart: `{chart}`"]
    lines += ["", "HTML reports: `reports/monitoring/drift_<scenario>.html` and "
              "`quality_<scenario>.html`. "
              "MLflow filter: `tags.step = 'monitoring'`."]
    path = resolve_path(cfg, "reports_dir") / "monitoring_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- #
# Replay: send bookings to the running API (fills the prediction log for `log`)
# --------------------------------------------------------------------------- #
def _post(url: str, body: dict) -> int:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status
    except urllib.error.HTTPError as e:
        return e.code


def replay(cfg: dict, source: str = "time", n: int = 1000, url: str = "http://localhost:8000",
           corruption: str | None = None) -> dict:
    """POST `n` bookings to the API. Clean ones go in batches; corrupted ones one by one,
    so each bad booking gets its own 422 and the good ones still get predictions."""
    if source not in ("test", "time"):
        raise ValueError("source must be 'test' or 'time'")
    _, cur, _ = build_datasets(cfg, source)
    sample = cur.sample(min(n, len(cur)), random_state=cfg["project"]["random_seed"])
    payload = to_api_payload(sample)
    url = url.rstrip("/")
    codes: Counter = Counter()
    if corruption:
        payload = corrupt(payload, corruption, monitoring_config(cfg)["corrupt_share"],
                          cfg["project"]["random_seed"])
        for b in payload:
            codes[_post(f"{url}/predict", b)] += 1
    else:
        for i in range(0, len(payload), 500):
            batch = payload[i:i + 500]
            codes[_post(f"{url}/predict/batch", {"bookings": batch})] += len(batch)
    out = {"source": source, "corruption": corruption, "sent": len(payload),
           "status_codes": {str(k): v for k, v in sorted(codes.items())}}
    logger.info("Replay: %s", out)
    return out


# --------------------------------------------------------------------------- #
# Validate: the test set (clean or changed) through the deployed API
# --------------------------------------------------------------------------- #
def _post_json(url: str, body: dict) -> tuple[int, dict | None]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach the API at {url} ({e.reason}). Is it running?") from e


def api_predict(url: str, payload: list[dict], batch_size: int = 500
                ) -> tuple[list[float | None], Counter]:
    """Send bookings to the API: batches first; a batch rejected with 422 is resent one by one,
    so each bad booking gets its own 422 and the good ones still get predictions.
    Returns the API's cancel_probability per booking (None if rejected) and status counts."""
    url = url.rstrip("/")
    probs: list[float | None] = [None] * len(payload)
    codes: Counter = Counter()
    for i in range(0, len(payload), batch_size):
        chunk = payload[i:i + batch_size]
        status, body = _post_json(f"{url}/predict/batch", {"bookings": chunk})
        if status == 200:
            for j, pred in enumerate(body["predictions"]):
                probs[i + j] = pred["cancel_probability"]
            codes[200] += len(chunk)
        elif status == 422:
            for j, booking in enumerate(chunk):
                s1, b1 = _post_json(f"{url}/predict", booking)
                codes[s1] += 1
                if s1 == 200:
                    probs[i + j] = b1["cancel_probability"]
        else:
            raise RuntimeError(f"The API answered {status} at {url}/predict/batch. "
                               "If 503: no model loaded; run curl -X POST "
                               f"{url}/model/reload after registering a champion.")
    return probs, codes


def baseline_metrics(cfg: dict) -> dict | None:
    """The monitoring baseline: the champion's metrics on the validation set (held out from
    train by the evaluate step). Step 7 checks that the deployed model reaches them on the
    untouched test set."""
    path = resolve_path(cfg, "metrics_dir") / "model_metrics.json"
    if not path.exists():
        return None
    mm = json.loads(path.read_text())
    ref = mm.get("validation") or mm.get("test", {})  # "test": files from before the change
    return {k: round(float(ref[k]), 4) for k in ("roc_auc", "pr_auc", "recall", "precision", "f1")
            if k in ref}


def validate(cfg: dict, corruption: str | None = None, url: str = "http://localhost:8000",
             n: int | None = None, use_model: bool = True, log_mlflow: bool = True) -> dict:
    """Send the test set (clean, or with 2+ features changed) through the deployed API.

    Metrics come from the API's own answers and are compared with the baseline. Drift of what
    the API received is checked against the training data, with the API's predictions as the
    prediction column and the true outcomes as the target.
    """
    from src.api import Booking, bookings_to_frame

    m = monitoring_config(cfg)
    target, seed = cfg["target"], cfg["project"]["random_seed"]
    name = f"validate_{corruption}" if corruption else "validate_clean"
    test = load_processed(resolve_path(cfg, "test"))
    if n and n < len(test):
        test = test.sample(n, random_state=seed).reset_index(drop=True)
    payload = to_api_payload(test)
    if corruption:
        payload = corrupt(payload, corruption, m["validate_share"], seed)
    changed = {"random_values": ["lead_time", "adr"],
               "swapped": ["lead_time", "adr", "market_segment", "distribution_channel"],
               "out_of_range": ["lead_time", "adr"]}.get(corruption, [])

    probs, codes = api_predict(url, payload)
    keep = [i for i, p in enumerate(probs) if p is not None]
    html_dir, json_dir = monitoring_dirs(cfg)
    out = {"scenario": name, "reference": "train set",
           "current": "test set through the API" + (f", {corruption} ({m['validate_share']:.0%})"
                                                    if corruption else " (unchanged)"),
           "url": url, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "sent": len(payload), "accepted": len(keep), "rejected": len(payload) - len(keep),
           "status_codes": {str(k): v for k, v in sorted(codes.items())},
           "changed_columns": changed}
    if len(keep) < m["min_rows"]:
        out.update(status="not_enough_data", reference_rows=0, current_rows=len(keep),
                   message=f"only {len(keep)} bookings accepted (min_rows = {m['min_rows']})")
        save_json(out, json_dir / f"{name}.json")
        return out

    cur = bookings_to_frame([Booking(**payload[i]) for i in keep], cfg)
    cur[PREDICTION_COL] = [probs[i] for i in keep]
    cur[target] = test[target].to_numpy()[keep]
    ref = load_processed(resolve_path(cfg, "train"))
    out.update(reference_rows=int(len(ref)), current_rows=int(len(cur)))

    quality_path = html_dir / f"quality_{name}.html"
    out["api_performance"] = run_quality(cur, cfg, quality_path, name)
    out["quality_report"] = str(quality_path)
    base = baseline_metrics(cfg)
    if base:
        out["baseline"] = base
        out["roc_auc_vs_baseline"] = round(out["api_performance"]["roc_auc"] - base["roc_auc"], 4)
        out["matches_baseline"] = abs(out["roc_auc_vs_baseline"]) <= 0.01

    model = load_champion(cfg) if use_model else None
    if model is not None:
        ref = ref.assign(**{PREDICTION_COL: score(model, ref, cfg)})
        # Is the API serving the registered champion? Same bookings, both ways.
        local = score(model, cur, cfg)
        out["served_vs_registered_max_diff"] = round(
            float(np.max(np.abs(local - cur[PREDICTION_COL].to_numpy()))), 6)
    html_path = html_dir / f"drift_{name}.html"
    out.update(run_drift(ref, cur, cfg, html_path, name), status="ok", report=str(html_path))
    out["changed_columns_flagged"] = [c for c in changed if c in out["drifted_columns"]]
    out["mean_cancel_probability"] = {
        "reference": round(float(ref[PREDICTION_COL].mean()), 4) if PREDICTION_COL in ref else None,
        "current": round(float(cur[PREDICTION_COL].mean()), 4)}
    drop = -(out.get("roc_auc_vs_baseline") or 0.0)
    out["performance_drop"] = drop >= m["max_roc_auc_drop"] if base else None
    out["alert"] = bool(out["dataset_drift"] or out["prediction_drift"] or out["target_drift"]
                        or out["performance_drop"] or out["rejected"] > 0
                        or out["changed_columns_flagged"])
    save_json(out, json_dir / f"{name}.json")
    logger.info("%s: %d/%d accepted, API ROC-AUC %.4f (baseline %s), %d/%d features drifted, "
                "alert=%s", name, out["accepted"], out["sent"], out["api_performance"]["roc_auc"],
                base["roc_auc"] if base else "n/a", out["n_drifted"], out["n_columns"],
                out["alert"])
    if log_mlflow:
        log_to_mlflow(cfg, out, html_path)
    return out


def show(cfg: dict, name: str) -> str:
    """A short, readable verdict of one saved run, e.g. `validate_clean` or `time`."""
    _, json_dir = monitoring_dirs(cfg)
    r = json.loads((json_dir / f"{name}.json").read_text())
    yes = {True: "YES", False: "no", None: "n/a"}
    lines = [f"{name}: {r['current']} (reference: {r['reference']})"]
    if "sent" in r:
        lines.append(f"  bookings sent / accepted / rejected:  {r['sent']:,} / {r['accepted']:,}"
                     f" / {r['rejected']:,}")
    if r.get("status") != "ok":
        return "\n".join([*lines, f"  {r.get('message', r.get('status'))}"])
    perf, base = r.get("api_performance") or r.get("current_performance"), r.get("baseline")
    if perf:
        line = f"  ROC-AUC of the deployed model:        {perf['roc_auc']:.4f}"
        if base:
            line += (f"   (baseline from validation {base['roc_auc']:.4f}, change "
                     f"{r['roc_auc_vs_baseline']:+.4f})")
        lines.append(line)
        lines.append(f"  recall / precision / F1:              {perf['recall']:.3f} / "
                     f"{perf['precision']:.3f} / {perf['f1']:.3f}")
    diff = r.get("served_vs_registered_max_diff")
    if diff is not None:
        lines.append("  API serves the registered champion:   "
                     + ("yes" if diff < 1e-6 else f"max difference {diff}"))
    top = ", ".join(r["drifted_columns"][:6]) + (", ..." if r["n_drifted"] > 6 else "")
    lines.append(f"  drifted features (Evidently):        {r['n_drifted']} of {r['n_columns']}"
                 + (f" ({top})" if top else ""))
    lines.append(f"  dataset / prediction / target drift:  {yes[r.get('dataset_drift')]} / "
                 f"{yes[r.get('prediction_drift')]} / {yes[r.get('target_drift')]}")
    if r.get("changed_columns"):
        flagged = ", ".join(r.get("changed_columns_flagged") or []) or "none"
        lines.append(f"  corrupted columns:                    {', '.join(r['changed_columns'])}"
                     f"   flagged: {flagged}")
    lines.append(f"  ALERT:                                {yes[r.get('alert')]}")
    lines.append(f"  reports: {r.get('report')}"
                 + (f", {r['quality_report']}" if r.get("quality_report") else ""))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift monitoring with Evidently.")
    parser.add_argument("command", nargs="?", default="drift",
                        choices=["drift", "replay", "validate", "dashboard", "show"])
    parser.add_argument("--name", default="validate_clean",
                        help="show: which saved run (e.g. validate_clean, validate_swapped, time)")
    parser.add_argument("--scenario", nargs="+", default=["all"], choices=SCENARIOS + ["all"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-model", action="store_true", help="features only, no scoring")
    parser.add_argument("--no-mlflow", action="store_true", help="don't log MLflow runs")
    parser.add_argument("--source", default="time", choices=["test", "time"],
                        help="replay: which bookings to send")
    parser.add_argument("--corrupt", default=None, choices=CORRUPTIONS,
                        help="replay / validate: corrupt the bookings first")
    parser.add_argument("--n", type=int, default=None,
                        help="replay (default 1000) / validate (default: all): number of bookings")
    parser.add_argument("--reset", action="store_true", help="dashboard: start it afresh")
    parser.add_argument("--port", type=int, default=8001, help="dashboard: port for evidently ui")
    parser.add_argument("--url", default="http://localhost:8000", help="replay: API address")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "replay":
        print(replay(cfg, args.source, args.n or 1000, args.url, args.corrupt))
        return
    if args.command == "validate":
        out = validate(cfg, args.corrupt, args.url, args.n, use_model=not args.no_model,
                       log_mlflow=not args.no_mlflow)
        print("Summary:", write_summary(cfg))
        print(show(cfg, out["scenario"]))
        return
    if args.command == "show":
        print(show(cfg, args.name))
        return
    if args.command == "dashboard":
        path = setup_dashboard(cfg, reset=args.reset)
        print(f"Dashboard workspace: {path}\nStart it with:\n"
              f"  evidently ui --workspace {path} --port {args.port}\n"
              f"then open http://localhost:{args.port}")
        return
    scenarios = [s for s in SCENARIOS if s != "log"] if "all" in args.scenario \
        else args.scenario
    for s in scenarios:
        monitor(cfg, s, use_model=not args.no_model, log_mlflow=not args.no_mlflow)
    print("Summary:", write_summary(cfg))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
