"""Drift monitoring tests: corruptions, the schema layer, Evidently drift, end-to-end runs.

All on synthetic data (no Kaggle file, no trained model), so they run in GitHub Actions.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.api import Booking
from src.config import load_config
from src.monitoring import (
    API_PROJECT,
    PREDICTION_COL,
    SIM_PROJECT,
    _drifted,
    corrupt,
    load_prediction_log,
    monitor,
    run_drift,
    setup_dashboard,
    to_api_payload,
    validate,
    validate_bookings,
    write_summary,
)
from src.pipeline import run_all

EXAMPLE = Booking.model_config["json_schema_extra"]["example"]


@pytest.fixture
def project(tmp_project):
    """Synthetic project with clean data + train/test split (no model)."""
    root, cfg_path = tmp_project
    run_all(cfg_path, ["validate", "clean", "split"])
    return root, load_config(cfg_path)


def _payload(n: int = 50) -> list[dict]:
    return [dict(EXAMPLE, lead_time=i) for i in range(n)]


# --------------------------------------------------------------------------- #
# Corruptions + the schema layer
# --------------------------------------------------------------------------- #
def test_corrupt_share_zero_changes_nothing():
    p = _payload()
    assert corrupt(p, "unseen", share=0.0) == p


def test_corrupt_does_not_modify_input():
    p = _payload()
    before = [dict(b) for b in p]
    corrupt(p, "dropped", share=1.0)
    assert p == before


def test_corrupt_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown corruption"):
        corrupt(_payload(), "typo", share=1.0)


def test_out_of_range_is_partly_rejected_by_schema(cfg):
    X, counts = validate_bookings(corrupt(_payload(200), "out_of_range", 1.0), cfg)
    assert counts["sent"] == 200
    assert 0 < counts["rejected"] < 200       # lead_time > 1000 or adr > 5000 rejected...
    assert X["lead_time"].min() >= 600        # ...the rest gets through, far out of range


def test_swapped_columns(cfg):
    p = [dict(EXAMPLE, lead_time=30, adr=95.0)]
    (b,) = corrupt(p, "swapped", 1.0)
    assert (b["lead_time"], b["adr"]) == (95.0, 30)
    assert b["market_segment"] == EXAMPLE["distribution_channel"]
    X, counts = validate_bookings([b], cfg)   # 95.0 -> int is fine, so it gets through
    assert counts["accepted"] == 1 and X.loc[0, "market_segment"] == "TA/TO"


def test_unseen_string_category_passes_schema_but_literal_does_not(cfg):
    _, ok = validate_bookings([dict(EXAMPLE, market_segment="Metasearch")], cfg)
    _, bad = validate_bookings([dict(EXAMPLE, deposit_type="Prepaid")], cfg)
    assert ok["accepted"] == 1
    assert bad["rejected"] == 1 and "deposit_type: literal_error" in bad["rejection_reasons"]


def test_dropped_field_with_default_is_silently_accepted(cfg):
    no_meal = {k: v for k, v in EXAMPLE.items() if k != "meal"}
    no_adr = {k: v for k, v in EXAMPLE.items() if k != "adr"}
    X, counts = validate_bookings([no_meal, no_adr], cfg)
    assert counts["accepted"] == 1 and X.loc[0, "meal"] == "BB"   # default filled in
    assert counts["rejection_reasons"] == {"adr: missing": 1}


def test_to_api_payload_round_trips(project, cfg):
    root, pcfg = project
    test = pd.read_csv(pcfg["paths"]["test"], parse_dates=["arrival_date"])
    payload = to_api_payload(test.head(50))
    X, counts = validate_bookings(payload, pcfg)
    assert counts["rejected"] == 0
    pd.testing.assert_series_equal(X["lead_time"], test.head(50)["lead_time"],
                                   check_dtype=False)


# --------------------------------------------------------------------------- #
# Evidently drift
# --------------------------------------------------------------------------- #
def test_drift_direction_for_p_values_and_distances():
    assert _drifted("K-S p_value", 0.01, 0.05) and not _drifted("K-S p_value", 0.3, 0.05)
    assert _drifted("z", 0.0, 0.05) and not _drifted("z", 0.84, 0.05)  # Z-test: a bare name
    assert _drifted("Wasserstein distance (normed)", 0.4, 0.1)
    assert not _drifted("Jensen-Shannon distance", 0.02, 0.1)
    assert _drifted("psi", 0.3, 0.1) and not _drifted("psi", 0.04, 0.1)


def test_target_drift_needs_a_real_and_large_enough_rate_change(project):
    _, pcfg = project
    train = pd.read_csv(pcfg["paths"]["train"], parse_dates=["arrival_date"])
    rng = np.random.default_rng(1)
    low = train.assign(is_canceled=(rng.random(len(train)) < 0.25).astype(int))
    high = train.assign(is_canceled=(rng.random(len(train)) < 0.45).astype(int))
    assert run_drift(low, high, pcfg)["target_drift"] is True
    same = train.assign(is_canceled=(rng.random(len(train)) < 0.25).astype(int))
    assert run_drift(low, same, pcfg)["target_drift"] is False
    res = run_drift(low, high, pcfg)
    assert "is_canceled" not in res["drifted_columns"]  # reported apart from the features


def test_run_drift_finds_a_shifted_feature(project, tmp_path):
    _, pcfg = project
    train = pd.read_csv(pcfg["paths"]["train"], parse_dates=["arrival_date"])
    same = run_drift(train, train.copy(), pcfg)
    assert same["n_drifted"] == 0 and not same["dataset_drift"]

    shifted = train.assign(lead_time=train["lead_time"] * 3 + 200)
    res = run_drift(train, shifted, pcfg, html_path=tmp_path / "r.html")
    assert "lead_time" in res["drifted_columns"]
    assert res["columns"][0]["column"] == "lead_time"   # strongest drift sorted first
    assert (tmp_path / "r.html").stat().st_size > 0


def test_prediction_column_is_monitored_but_not_counted_as_a_feature(project):
    _, pcfg = project
    train = pd.read_csv(pcfg["paths"]["train"], parse_dates=["arrival_date"])
    rng = np.random.default_rng(0)
    ref = train.assign(**{PREDICTION_COL: rng.uniform(0, 0.3, len(train))})
    cur = train.assign(**{PREDICTION_COL: rng.uniform(0.6, 1.0, len(train))})
    res = run_drift(ref, cur, pcfg)
    assert res["prediction_drift"] is True
    assert PREDICTION_COL not in res["drifted_columns"]


# --------------------------------------------------------------------------- #
# End-to-end scenarios
# --------------------------------------------------------------------------- #
def test_monitor_scenarios_write_reports_and_summary(project):
    root, pcfg = project
    for scenario in ("test", "time", "unseen"):
        out = monitor(pcfg, scenario, use_model=False, log_mlflow=True)
        assert out["status"] == "ok"
        assert (root / f"reports/monitoring/drift_{scenario}.html").exists()
        saved = json.loads((root / f"reports/metrics/monitoring/{scenario}.json").read_text())
        assert saved["n_columns"] > 20
    assert saved["validation"]["rejected"] > 0                 # Prepaid deposits
    assert "vs_clean_current" in saved and saved["alert"]
    summary = write_summary(pcfg).read_text()
    assert "| test |" in summary and "| unseen |" in summary


def test_monitor_with_a_model_reports_prediction_drift_and_performance(project, monkeypatch):
    root, pcfg = project

    class FakeModel:  # stands in for the MLflow champion: P(cancel) rises with lead time
        metadata = None

        def predict(self, X):
            p = np.clip(X["lead_time"].to_numpy() / 400, 0, 1)
            return np.column_stack([1 - p, p])

    monkeypatch.setattr("src.monitoring.load_champion", lambda cfg: FakeModel())
    monkeypatch.setattr("src.monitoring.champion_cv_roc_auc", lambda cfg: 0.99)
    out = monitor(pcfg, "test", use_model=True, log_mlflow=False)
    assert out["prediction_drift"] is False and out["target_drift"] is False
    perf = out["current_performance"]
    assert {"pr_auc", "roc_auc", "recall", "precision", "f1", "accuracy"} <= set(perf)
    assert 0.5 < perf["roc_auc"] <= 1
    assert out["roc_auc_drop"] == round(0.99 - perf["roc_auc"], 4)
    assert out["performance_drop"] is True and out["alert"]   # far below the expected 0.99
    assert (root / "reports/monitoring/quality_test.html").exists()


def test_time_scenario_scores_quality_only_for_a_time_split_champion(project, monkeypatch):
    _, pcfg = project

    class FakeModel:
        metadata = None

        def predict(self, X):
            p = np.clip(X["lead_time"].to_numpy() / 400, 0, 1)
            return np.column_stack([1 - p, p])

    monkeypatch.setattr("src.monitoring.load_champion", lambda cfg: FakeModel())
    monkeypatch.setattr("src.monitoring.champion_cv_roc_auc", lambda cfg: None)
    random_split = monitor(pcfg, "time", use_model=True, log_mlflow=False)
    assert "current_performance" not in random_split   # the model trained on that data

    pcfg["split"] = {**pcfg["split"], "method": "time", "time_cutoff": "2017-04-01"}
    time_split = monitor(pcfg, "time", use_model=True, log_mlflow=False)
    assert "roc_auc" in time_split["current_performance"]


def test_empty_prediction_log_gives_no_verdict(project):
    root, pcfg = project
    pcfg["monitoring"] = {**pcfg.get("monitoring", {}),
                          "prediction_log": str(root / "missing.jsonl")}
    out = monitor(pcfg, "log", use_model=False, log_mlflow=False)
    assert out["status"] == "not_enough_data" and out["current_rows"] == 0


def test_prediction_log_is_read_with_the_api_features(cfg, tmp_path):
    log = tmp_path / "predictions.jsonl"
    rows = [{"timestamp": "2026-11-29T10:00:00+00:00", **EXAMPLE, "cancel_probability": 0.4,
             "will_cancel": False, "threshold": 0.5, "model_version": "3"}] * 3
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    X = load_prediction_log(log, cfg)
    assert len(X) == 3
    assert {"total_nights", "has_agent", "arrival_weekday", PREDICTION_COL} <= set(X.columns)
    assert X.loc[0, "total_nights"] == 4 and set(X["model_version"]) == {"3"}


# --------------------------------------------------------------------------- #
# Validation through the deployed API, and the dashboard
# --------------------------------------------------------------------------- #
def test_random_values_change_two_features_and_pass_the_schema(cfg):
    p = _payload(200)
    out = corrupt(p, "random_values", 1.0)
    X, counts = validate_bookings(out, cfg)
    assert counts["rejected"] == 0                      # valid values: the model must cope
    assert sum(a["lead_time"] != b["lead_time"] for a, b in zip(p, out, strict=True)) > 150
    assert sum(a["adr"] != b["adr"] for a, b in zip(p, out, strict=True)) > 150
    assert X["lead_time"].between(0, 737).all() and X["adr"].between(0, 510).all()


def _fake_api(monkeypatch):
    """Stand-in for the running API: schema check, then P(cancel) from lead time."""
    from pydantic import ValidationError

    def fake(url, payload, batch_size=500):
        probs, codes = [], Counter()
        for b in payload:
            try:
                Booking(**b)
            except ValidationError:
                probs.append(None)
                codes[422] += 1
                continue
            probs.append(min(b["lead_time"] / 400, 1.0))
            codes[200] += 1
        return probs, codes

    monkeypatch.setattr("src.monitoring.api_predict", fake)


def test_validate_clean_and_changed_test_data(project, monkeypatch):
    root, pcfg = project
    _fake_api(monkeypatch)
    (root / "reports/metrics").mkdir(parents=True, exist_ok=True)
    (root / "reports/metrics/model_metrics.json").write_text(json.dumps(
        {"validation": {"roc_auc": 0.9, "pr_auc": 0.8, "recall": 0.6, "precision": 0.7,
                        "f1": 0.65}}))

    clean = validate(pcfg, None, use_model=False, log_mlflow=False)
    assert clean["status"] == "ok" and clean["rejected"] == 0
    assert clean["accepted"] == clean["sent"] and clean["baseline"]["roc_auc"] == 0.9
    assert {"roc_auc", "pr_auc", "recall"} <= set(clean["api_performance"])
    assert "lead_time" not in clean["drifted_columns"]

    changed = validate(pcfg, "random_values", use_model=False, log_mlflow=False)
    assert changed["status"] == "ok" and changed["changed_columns"] == ["lead_time", "adr"]
    assert set(changed["changed_columns_flagged"]) == {"lead_time", "adr"} and changed["alert"]
    assert (root / "reports/metrics/monitoring/validate_random_values.json").exists()
    assert (root / "reports/monitoring/quality_validate_random_values.html").exists()
    summary = write_summary(pcfg).read_text()
    assert "through the deployed API" in summary and "lead_time, adr" in summary


def test_api_predict_resends_a_rejected_batch_one_by_one(monkeypatch):
    from src import monitoring

    calls = []

    def fake_post(url, body):
        calls.append(url)
        if url.endswith("/batch"):
            return 422, None
        ok = body["lead_time"] < 1000
        return (200, {"cancel_probability": 0.3}) if ok else (422, None)

    monkeypatch.setattr(monitoring, "_post_json", fake_post)
    p = [dict(EXAMPLE, lead_time=10), dict(EXAMPLE, lead_time=5000), dict(EXAMPLE, lead_time=20)]
    probs, codes = monitoring.api_predict("http://api", p)
    assert probs == [0.3, None, 0.3] and codes == Counter({200: 2, 422: 1})
    assert sum(u.endswith("/batch") for u in calls) == 1


def test_dashboard_projects_and_runs(project):
    root, pcfg = project
    path = setup_dashboard(pcfg)
    assert path == root / "monitoring_workspace"
    monitor(pcfg, "test", use_model=False, log_mlflow=False)   # adds a run to the simulation
    from evidently.ui.workspace import Workspace

    ws = Workspace.create(str(path))
    names = sorted(p.name for p in ws.list_projects())
    assert names == sorted([API_PROJECT, SIM_PROJECT])
    sim = ws.search_project(SIM_PROJECT)[0]
    assert len(ws.list_runs(sim.id)) == 1
    setup_dashboard(pcfg)                                       # idempotent: still two projects
    assert len(Workspace.create(str(path)).list_projects()) == 2
