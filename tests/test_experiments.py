"""Experiment runner on synthetic data with tiny FLAML budgets."""

from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
import pytest

from src import experiments as ex
from src.config import load_config, resolve_path

BUDGET = 3  # seconds per FLAML search


@pytest.fixture
def exp_cfg(tmp_project):
    """Synthetic project after the split, with the test set moved away: experiments only
    use the training bookings, so they must run without it."""
    from src.pipeline import run_all

    root, cfg_path = tmp_project
    run_all(cfg_path, ["validate", "clean", "split"])
    cfg = load_config(cfg_path)
    resolve_path(cfg, "test").unlink()
    return root, cfg


def _runs(root, experiment: str) -> pd.DataFrame:
    mlflow.set_tracking_uri(f"sqlite:///{root / 'mlflow.db'}")
    return mlflow.search_runs(
        experiment_names=["hotel-cancellation"],
        filter_string=f"tags.step = 'experiment' and tags.experiment = '{experiment}'",
    )


def test_cost_curve_and_best_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.9])
    curve = ex.cost_curve(y, p, cost_fn=100, cost_fp=150)
    at_05 = curve.loc[np.isclose(curve["threshold"], 0.5)].iloc[0]
    assert (at_05["fn"], at_05["fp"]) == (1, 0)
    assert at_05["cost_per_booking"] == pytest.approx(25.0)
    # FN is cheaper than FP here, but thresholds in (0.1, 0.35] catch both positives
    # with one false alarm (cost 37.5); (0.4, 0.9] misses one (cost 25) -> the winner.
    t = ex.best_cost_threshold(y, p, 100, 150)
    assert 0.4 < t <= 0.9
    assert ex.best_cost_threshold(y, p, cost_fn=1000, cost_fp=1) <= 0.35


def test_variant_config_does_not_touch_original(cfg):
    v = ex.variant_config(cfg, split={"method": "time"})
    assert v["split"]["method"] == "time"
    assert cfg["split"]["method"] == "random"
    assert v["split"]["time_cutoff"] == cfg["split"]["time_cutoff"]


def test_feature_overlap_flags_duplicates(raw_df, cfg):
    from src.data import clean, split

    vcfg = ex.variant_config(cfg, cleaning={"drop_duplicates": False})
    df, _ = clean(raw_df, vcfg)
    train, test = split(df, vcfg)
    test_dup = pd.concat([test, train.head(5)], ignore_index=True)
    seen = ex.feature_overlap(train, test_dup, vcfg)
    assert seen[-5:].all()


def test_split_experiment_logs_runs_and_summary(exp_cfg):
    root, cfg = exp_cfg
    rows = ex.run_experiment(cfg, "split", time_budget=BUDGET)
    assert [r["variant"] for r in rows] == ["random", "time"]
    time_row = rows[1]
    assert time_row["cutoff"] == cfg["split"]["time_cutoff"]
    assert 0 < time_row["holdout_roc_auc"] <= 1

    runs = _runs(root, "split")
    assert set(runs["tags.variant"]) == {"random", "time"}
    assert "metrics.holdout_roc_auc" in runs

    summary = (root / "reports/experiments_summary.md").read_text()
    assert "Random vs time-based split" in summary
    assert "holdout ROC-AUC:" in summary  # the random-vs-time comparison line
    # The default pipeline outputs are untouched, and the test set was never needed.
    assert not resolve_path(cfg, "test").exists()
    assert not (root / "reports/metrics/automl_results.json").exists()


def test_duplicates_experiment(exp_cfg):
    root, cfg = exp_cfg
    rows = {r["variant"]: r for r in ex.run_experiment(cfg, "duplicates", time_budget=BUDGET)}
    assert rows["keep"]["rows_clean"] > rows["drop"]["rows_clean"]
    assert rows["keep"]["holdout_seen_in_train_rate"] >= rows["drop"]["holdout_seen_in_train_rate"]
    assert set(_runs(root, "duplicates")["tags.variant"]) == {"keep", "drop"}


def test_budget_experiment(exp_cfg):
    root, cfg = exp_cfg
    rows = ex.run_experiment(cfg, "budget", time_budget=2, budgets=[2, 4], families=["lrl1"])
    assert [r["experiment"] for r in rows] == ["budget_sweep", "budget_sweep", "estimator_family"]
    assert rows[-1]["best_estimator"] == "lrl1"
    assert len(_runs(root, "budget_sweep")) == 2
    assert len(_runs(root, "estimator_family")) == 1


def test_threshold_experiment_uses_validation_not_holdout(exp_cfg, monkeypatch):
    root, cfg = exp_cfg
    seen_sizes = []
    real = ex.best_cost_threshold

    def spy(y, proba, cost_fn, cost_fp):
        seen_sizes.append(len(y))
        return real(y, proba, cost_fn, cost_fp)

    monkeypatch.setattr(ex, "best_cost_threshold", spy)
    rows = {r["variant"]: r for r in ex.run_experiment(cfg, "threshold", time_budget=BUDGET)}
    assert set(rows) == {"config", "cost_tuned", "f1_tuned"}
    # The threshold was picked on the validation rows, not on test.
    assert seen_sizes == [rows["cost_tuned"]["val_rows"]]
    assert rows["cost_tuned"]["val_rows"] != rows["cost_tuned"]["holdout_rows"]
    # On validation, the tuned threshold is never worse than the default.
    assert rows["cost_tuned"]["val_cost_per_booking"] <= rows["config"]["val_cost_per_booking"]
    assert len(_runs(root, "threshold")) == 3
    assert "Decision threshold" in (root / "reports/experiments_summary.md").read_text()


def test_cli_rejects_unknown_experiment():
    with pytest.raises(SystemExit):
        ex.main(["--exp", "nope"])
