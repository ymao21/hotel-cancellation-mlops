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
    log             current = the API prediction log (PREDICTION_LOG): the production check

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

CORRUPTIONS = ["out_of_range", "swapped", "unseen", "dropped"]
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
    """Corrupt `share` of the bookings in one of the four ways from the proposal."""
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
            else:  # dropped: some fields have defaults in the API, some are required
                b.pop(["children", "meal", "total_of_special_requests", "adr",
                       "deposit_type"][rng.integers(5)], None)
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
              html_path: Path | None = None) -> dict:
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
                                     per_column_method=per_column)]).run(
        Dataset.from_pandas(cur[cols].copy(), data_definition=definition),
        Dataset.from_pandas(ref[cols].copy(), data_definition=definition),
    )
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html_path))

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


def run_quality(cur: pd.DataFrame, cfg: dict, html_path: Path | None = None) -> dict:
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
    result = Report([ClassificationPreset(probas_threshold=threshold)]).run(
        Dataset.from_pandas(df, data_definition=definition), None)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(html_path))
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
            out["current_performance"] = run_quality(cur, cfg, quality_path)
            out["quality_report"] = str(quality_path)
            cv = champion_cv_roc_auc(cfg)
            if cv is not None:
                out["champion_cv_roc_auc"] = cv
                out["roc_auc_drop"] = round(cv - out["current_performance"]["roc_auc"], 4)
    if target in ref and target in cur:
        out["actual_cancel_rate"] = {"reference": round(float(ref[target].mean()), 4),
                                     "current": round(float(cur[target].mean()), 4)}

    html_path = html_dir / f"drift_{scenario}.html"
    out.update(run_drift(ref, cur, cfg, html_path), status="ok", report=str(html_path))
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
        for k, v in (out.get("current_performance") or {}).items():
            metrics[f"current_{k}"] = v
        if "validation" in out:
            metrics["rejected_by_schema"] = out["validation"]["rejected"]
        mlflow.log_metrics(metrics)
        mlflow.log_dict({k: v for k, v in out.items() if k != "report"},
                        f"drift_{out['scenario']}.json")
        mlflow.log_artifact(str(html_path))
        if out.get("quality_report"):
            mlflow.log_artifact(out["quality_report"])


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
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift monitoring with Evidently.")
    parser.add_argument("command", nargs="?", default="drift", choices=["drift", "replay"])
    parser.add_argument("--scenario", nargs="+", default=["all"], choices=SCENARIOS + ["all"])
    parser.add_argument("--config", default=None)
    parser.add_argument("--no-model", action="store_true", help="features only, no scoring")
    parser.add_argument("--no-mlflow", action="store_true", help="don't log MLflow runs")
    parser.add_argument("--source", default="time", choices=["test", "time"],
                        help="replay: which bookings to send")
    parser.add_argument("--corrupt", default=None, choices=CORRUPTIONS,
                        help="replay: corrupt the bookings first")
    parser.add_argument("--n", type=int, default=1000, help="replay: number of bookings")
    parser.add_argument("--url", default="http://localhost:8000", help="replay: API address")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "replay":
        print(replay(cfg, args.source, args.n, args.url, args.corrupt))
        return
    scenarios = [s for s in SCENARIOS if s != "log"] if "all" in args.scenario \
        else args.scenario
    for s in scenarios:
        monitor(cfg, s, use_model=not args.no_model, log_mlflow=not args.no_mlflow)
    print("Summary:", write_summary(cfg))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
