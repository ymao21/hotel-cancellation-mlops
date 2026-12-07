"""Experiments on top of the default pipeline, logged as comparable MLflow runs.

Every variant is one MLflow run in the project experiment (`training.experiment_name`),
tagged `step=experiment`, `experiment=<name>` and `variant=<name>`, so in the MLflow UI
you can filter with  tags.step = 'experiment' and tags.experiment = 'split'.

Experiments (each cleans the raw data, keeps only the bookings of the project's training set
and splits them into train and a "holdout" in memory; nothing in data/processed,
reports/metrics/*.json or the Model Registry is touched, so the default pipeline is
unchanged). The project's test set is never read: it is kept for step 7, when it goes
through the deployed API. The holdout plays the role of a test set inside each experiment.
    split       random (stratified) vs time-based split (cutoff `split.time_cutoff`)
    duplicates  keep vs drop duplicate rows (`cleaning.drop_duplicates`)
    budget      AutoML time budget sweep + one FLAML search per algorithm family
    threshold   decision threshold that minimises cost per booking, chosen on a
                validation split taken from TRAIN (the holdout is only used to report)

Each run appends to reports/metrics/experiments/<exp>.json, and
reports/experiments_summary.md is rebuilt from all of them.

Run from the project root (needs data/raw/hotel_bookings.csv and data/processed/train.csv,
i.e. after `python -m src.pipeline --step validate --step clean --step split`):
    python -m src.experiments --exp split
    python -m src.experiments --exp budget --budgets 60 300 900
    python -m src.experiments --exp threshold --time-budget 120
"""

from __future__ import annotations

import argparse
import copy
import logging
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_path
from src.data import clean, load_processed, load_raw, save_json, split
from src.features import build_preprocessor, split_xy
from src.labels import algorithm_name
from src.metrics import best_f1_threshold, compute_metrics
from src.train import load_json, read_search_log, setup_mlflow

logger = logging.getLogger(__name__)

EXPERIMENTS = ("split", "duplicates", "budget", "threshold")
DEFAULT_BUDGETS = (60, 300, 900)
DEFAULT_FAMILIES = ("lrl1", "rf", "xgboost", "lgbm")
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
HOLDOUT_KEYS = ("roc_auc", "pr_auc", "f1", "precision", "recall", "accuracy", "cost_per_booking")


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def variant_config(cfg: dict, **overrides: dict) -> dict:
    """Deep copy of cfg with some sections updated, e.g. split={"method": "time"}."""
    out = copy.deepcopy(cfg)
    for section, values in overrides.items():
        out[section] = {**out.get(section, {}), **values}
    return out


def training_bookings_only(clean_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """The rows of `clean_df` whose booking is in the project's training set (train.csv).

    Every variant re-cleans the raw file, which also holds the test bookings. Matching on all
    cleaned columns keeps only training bookings (every copy of one when duplicates are kept),
    so no experiment ever sees a test booking.
    """
    train = load_processed(resolve_path(cfg, "train"))
    cols = [c for c in train.columns if c in clean_df.columns]

    def key(d: pd.DataFrame) -> pd.Series:
        return pd.util.hash_pandas_object(d[cols].astype(str), index=False)

    return clean_df[key(clean_df).isin(set(key(train))).to_numpy()].reset_index(drop=True)


def prepare_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """raw -> clean -> training bookings only -> split, all in memory.

    Returns (train, holdout, info). The holdout is split off the training bookings with the
    variant's split method (random or time), so it plays the role of a test set without
    touching the real one.
    """
    clean_df, report = clean(load_raw(resolve_path(cfg, "raw_data")), cfg)
    clean_df = training_bookings_only(clean_df, cfg)
    train, holdout = split(clean_df, cfg)
    info = {"rows_clean": report["rows_clean"], "rows_training_bookings": len(clean_df),
            "train_rows": len(train), "holdout_rows": len(holdout),
            "train_cancel_rate": round(float(train[cfg["target"]].mean()), 4),
            "holdout_cancel_rate": round(float(holdout[cfg["target"]].mean()), 4)}
    return train, holdout, info


def feature_overlap(train: pd.DataFrame, holdout: pd.DataFrame, cfg: dict) -> np.ndarray:
    """True for holdout rows whose model inputs appear exactly in train (seen before)."""
    X_train, _ = split_xy(train, cfg)
    X_hold, _ = split_xy(holdout, cfg)
    seen = set(pd.util.hash_pandas_object(X_train, index=False))
    return pd.util.hash_pandas_object(X_hold, index=False).isin(seen).to_numpy()


def fit_automl(cfg: dict, train: pd.DataFrame, budget: float, estimators: list[str]) -> dict:
    """FLAML search on TRAIN (same preprocessing and CV as src.train.run_automl).

    Returns the fitted preprocessor and AutoML object plus a small search summary.
    """
    from flaml import AutoML  # slow import

    a = cfg["training"]["automl"]
    X, y = split_xy(train, cfg)
    prep = build_preprocessor(cfg, train)
    Xt = prep.fit_transform(X)
    automl = AutoML()
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "flaml.log"
        start = time.time()
        automl.fit(
            Xt, y.to_numpy(), task="classification", metric="roc_auc", time_budget=budget,
            eval_method=a["eval_method"], n_splits=a["n_splits"],
            estimator_list=list(estimators), log_file_name=str(log_path), log_type="all",
            seed=cfg["project"]["random_seed"], verbose=0, mlflow_logging=False,
        )
        seconds = time.time() - start
        n_trials = len(read_search_log(log_path))
    return {"prep": prep, "automl": automl, "best_estimator": automl.best_estimator,
            "cv_roc_auc": round(1 - float(automl.best_loss), 4), "n_trials": n_trials,
            "search_seconds": round(seconds, 1)}


def predict(fit: dict, df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, np.ndarray]:
    X, y = split_xy(df, cfg)
    return y, fit["automl"].predict_proba(fit["prep"].transform(X))[:, 1]


def score(y, proba, cfg: dict, threshold: float | None = None) -> dict:
    m = cfg["metric"]
    return compute_metrics(y, proba, m.get("threshold", 0.5) if threshold is None else threshold,
                           m["cost_false_negative"], m["cost_false_positive"])


def cost_curve(y, proba, cost_fn: float, cost_fp: float,
               grid: np.ndarray = THRESHOLD_GRID) -> pd.DataFrame:
    """Cost per booking (FN * cost_fn + FP * cost_fp) / n for every threshold in grid."""
    y = np.asarray(y).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = proba[None, :] >= grid[:, None]
    fn = ((~pred) & (y == 1)).sum(axis=1)
    fp = (pred & (y == 0)).sum(axis=1)
    return pd.DataFrame({"threshold": grid, "fn": fn, "fp": fp,
                         "cost_per_booking": (fn * cost_fn + fp * cost_fp) / len(y)})


def best_cost_threshold(y, proba, cost_fn: float, cost_fp: float) -> float:
    """Threshold with the lowest cost per booking (ties -> the lowest threshold)."""
    curve = cost_curve(y, proba, cost_fn, cost_fp)
    return float(curve.loc[curve["cost_per_booking"].idxmin(), "threshold"])


def _safe_auc(y, proba) -> float | None:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return None
    return round(compute_metrics(y, proba)["roc_auc"], 4)


def log_run(cfg: dict, experiment: str, variant: str, params: dict, metrics: dict,
            group: str, extra: dict | None = None) -> str:
    """One MLflow run per variant. Returns the run id."""
    setup_mlflow(cfg)
    with mlflow.start_run(run_name=f"exp_{experiment}_{variant}") as run:
        mlflow.set_tags({"step": "experiment", "experiment": experiment, "variant": variant,
                         "experiment_group": group})
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        if extra:
            mlflow.log_dict(extra, f"{experiment}_{variant}.json")
    return run.info.run_id


def _row(variant: str, fit: dict, hold_m: dict, info: dict, **more) -> dict:
    return {"variant": variant, "best_estimator": fit["best_estimator"],
            "cv_roc_auc": fit["cv_roc_auc"], "n_trials": fit["n_trials"],
            "search_seconds": fit["search_seconds"], **info,
            **{f"holdout_{k}": round(hold_m[k], 4) for k in HOLDOUT_KEYS}, **more}


def _budget(cfg: dict, budget: float | None) -> float:
    return budget if budget is not None else cfg["training"]["automl"]["time_budget_s"]


def _group() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _metrics_for_mlflow(row: dict) -> dict:
    skip = {"variant", "best_estimator", "estimators", "split_method", "cutoff"}
    return {k: v for k, v in row.items()
            if k not in skip and isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def exp_split(cfg: dict, budget: float | None = None) -> list[dict]:
    """Random (stratified) vs time-based split, same cleaning and AutoML budget."""
    budget, group, rows = _budget(cfg, budget), _group(), []
    estimators = cfg["training"]["automl"]["estimators"]
    for method in ("random", "time"):
        vcfg = variant_config(cfg, split={"method": method})
        train, holdout, info = prepare_data(vcfg)
        fit = fit_automl(vcfg, train, budget, estimators)
        y, proba = predict(fit, holdout, vcfg)
        m = score(y, proba, vcfg)
        row = _row(method, fit, m, info,
                   cv_holdout_gap=round(fit["cv_roc_auc"] - m["roc_auc"], 4),
                   cutoff=vcfg["split"]["time_cutoff"] if method == "time" else "")
        row["run_id"] = log_run(
            vcfg, "split", method,
            {"split_method": method, "time_cutoff": vcfg["split"]["time_cutoff"],
             "holdout_size": vcfg["split"]["test_size"], "time_budget_s": budget,
             "estimators": ",".join(estimators)},
            _metrics_for_mlflow(row), group)
        rows.append(row)
    return rows


def exp_duplicates(cfg: dict, budget: float | None = None) -> list[dict]:
    """Keep vs drop duplicate rows. Also scores the holdout rows the model has NOT seen
    in train, so the inflation from duplicates leaking into the holdout is visible."""
    budget, group, rows = _budget(cfg, budget), _group(), []
    estimators = cfg["training"]["automl"]["estimators"]
    for drop in (True, False):
        variant = "drop" if drop else "keep"
        vcfg = variant_config(cfg, cleaning={"drop_duplicates": drop})
        train, holdout, info = prepare_data(vcfg)
        fit = fit_automl(vcfg, train, budget, estimators)
        y, proba = predict(fit, holdout, vcfg)
        m = score(y, proba, vcfg)
        y, seen = np.asarray(y), feature_overlap(train, holdout, vcfg)
        row = _row(variant, fit, m, info,
                   holdout_seen_in_train_rate=round(float(seen.mean()), 4),
                   holdout_roc_auc_unseen=_safe_auc(y[~seen], proba[~seen]))
        row["run_id"] = log_run(
            vcfg, "duplicates", variant,
            {"drop_duplicates": drop, "split_method": vcfg["split"]["method"],
             "time_budget_s": budget, "estimators": ",".join(estimators)},
            _metrics_for_mlflow(row), group)
        rows.append(row)
    return rows


def exp_budget(cfg: dict, budgets=DEFAULT_BUDGETS, families=DEFAULT_FAMILIES,
               family_budget: float | None = None) -> list[dict]:
    """Time budget sweep (all families) + one search per family at a fixed budget."""
    group, rows = _group(), []
    train, holdout, info = prepare_data(cfg)
    all_est = list(cfg["training"]["automl"]["estimators"])
    plan = [("budget_sweep", f"{b:g}s", float(b), all_est) for b in budgets]
    fb = _budget(cfg, family_budget)
    plan += [("estimator_family", est, float(fb), [est]) for est in families]
    for experiment, variant, budget, estimators in plan:
        fit = fit_automl(cfg, train, budget, estimators)
        y, proba = predict(fit, holdout, cfg)
        m = score(y, proba, cfg)
        row = _row(variant, fit, m, info, experiment=experiment, time_budget_s=budget,
                   estimators=",".join(estimators))
        row["run_id"] = log_run(
            cfg, experiment, variant,
            {"time_budget_s": budget, "estimators": ",".join(estimators),
             "split_method": cfg["split"]["method"]},
            _metrics_for_mlflow(row), group)
        rows.append(row)
    return rows


def exp_threshold(cfg: dict, budget: float | None = None, val_size: float = 0.2) -> list[dict]:
    """Pick the threshold on a validation split carved out of TRAIN, report it on the holdout.

    The model is fit on the remaining train rows only, so validation is truly held out.
    Variants: the config threshold, the cost-minimising threshold, the F1-maximising one.
    """
    budget, group = _budget(cfg, budget), _group()
    m_cfg = cfg["metric"]
    cost_fn, cost_fp = m_cfg["cost_false_negative"], m_cfg["cost_false_positive"]
    train, holdout, info = prepare_data(cfg)
    fit_df, val_df = train_test_split(train, test_size=val_size, stratify=train[cfg["target"]],
                                      random_state=cfg["project"]["random_seed"])
    fit = fit_automl(cfg, fit_df, budget, cfg["training"]["automl"]["estimators"])
    y_val, p_val = predict(fit, val_df, cfg)
    y_hold, p_hold = predict(fit, holdout, cfg)
    info = {**info, "fit_rows": len(fit_df), "val_rows": len(val_df)}

    curve = cost_curve(y_val, p_val, cost_fn, cost_fp)
    thresholds = {
        "config": float(m_cfg.get("threshold", 0.5)),
        "cost_tuned": best_cost_threshold(y_val, p_val, cost_fn, cost_fp),
        "f1_tuned": best_f1_threshold(y_val, p_val),
    }
    rows = []
    for variant, t in thresholds.items():
        val_m, hold_m = score(y_val, p_val, cfg, t), score(y_hold, p_hold, cfg, t)
        row = _row(variant, fit, hold_m, info, threshold=round(t, 2),
                   val_cost_per_booking=round(val_m["cost_per_booking"], 4),
                   val_f1=round(val_m["f1"], 4))
        row["run_id"] = log_run(
            cfg, "threshold", variant,
            {"threshold": t, "cost_false_negative": cost_fn, "cost_false_positive": cost_fp,
             "val_size": val_size, "time_budget_s": budget,
             "chosen_on": "validation split of train"},
            _metrics_for_mlflow(row), group,
            extra={"cost_curve_val": curve.round(4).to_dict(orient="records")})
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Results + summary
# --------------------------------------------------------------------------- #
def results_dir(cfg: dict) -> Path:
    return resolve_path(cfg, "metrics_dir") / "experiments"


def save_results(cfg: dict, exp: str, rows: list[dict]) -> Path:
    """Latest result of each experiment, one JSON per experiment."""
    path = results_dir(cfg) / f"{exp}.json"
    save_json({"experiment": exp, "ran_at": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows},
              path)
    return path


def _fmt(v, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def _table(rows: list[dict], cols: list[tuple[str, str]]) -> list[str]:
    out = ["| " + " | ".join(h for h, _ in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(
            _fmt(r.get(k), 2 if ("cost" in k or k == "threshold") else 4) for _, k in cols
        ) + " |")
    return out


SECTIONS = {
    "split": (
        "Random vs time-based split",
        "Same cleaning and AutoML budget. The random split mixes future bookings into "
        "train, so the gap between the two holdout ROC-AUCs is how much it overstates "
        "performance on bookings that arrive later.",
        [("Split", "variant"), ("Train rows", "train_rows"), ("Holdout rows", "holdout_rows"),
         ("Best model", "best_estimator"), ("CV ROC-AUC", "cv_roc_auc"),
         ("Holdout ROC-AUC", "holdout_roc_auc"), ("CV - holdout", "cv_holdout_gap"),
         ("Holdout F1", "holdout_f1"), ("Cost / booking", "holdout_cost_per_booking")],
    ),
    "duplicates": (
        "Keeping vs dropping duplicates",
        "\"Seen in train\" is the share of holdout rows whose model inputs also appear in "
        "train. \"Unseen ROC-AUC\" scores only the other rows, i.e. the honest number.",
        [("Duplicates", "variant"), ("Clean rows", "rows_clean"), ("Best model", "best_estimator"),
         ("CV ROC-AUC", "cv_roc_auc"), ("Holdout ROC-AUC", "holdout_roc_auc"),
         ("Holdout seen in train", "holdout_seen_in_train_rate"),
         ("Unseen ROC-AUC", "holdout_roc_auc_unseen"), ("Holdout F1", "holdout_f1")],
    ),
    "budget": (
        "AutoML time budget and algorithm families",
        "`budget_sweep`: all configured families with a growing budget. "
        "`estimator_family`: one family at a time at the same budget.",
        [("Experiment", "experiment"), ("Variant", "variant"), ("Budget (s)", "time_budget_s"),
         ("Best model", "best_estimator"), ("Trials", "n_trials"),
         ("Search (s)", "search_seconds"), ("CV ROC-AUC", "cv_roc_auc"),
         ("Holdout ROC-AUC", "holdout_roc_auc"), ("Holdout F1", "holdout_f1")],
    ),
    "threshold": (
        "Decision threshold on the cost metric",
        "Thresholds are chosen on a validation split taken from train (the model is fit on "
        "the rest of train). The holdout columns only report the result.",
        [("Variant", "variant"), ("Threshold", "threshold"),
         ("Val cost / booking", "val_cost_per_booking"),
         ("Holdout cost / booking", "holdout_cost_per_booking"),
         ("Holdout precision", "holdout_precision"),
         ("Holdout recall", "holdout_recall"), ("Holdout F1", "holdout_f1")],
    ),
}


def write_summary(cfg: dict) -> Path:
    """reports/experiments_summary.md from every saved experiment result."""
    m = cfg["metric"]
    lines = ["# Experiments summary", "",
             "Written by `python -m src.experiments`. Every row is an MLflow run in the "
             f"`{cfg['training']['experiment_name']}` experiment tagged `step=experiment` "
             "(filter: `tags.step = 'experiment'`).", "",
             f"Cost per booking uses FN = {m['cost_false_negative']}, "
             f"FP = {m['cost_false_positive']} (`metric` in the config). Every experiment "
             "uses only the training bookings; its holdout is carved out of them, and the "
             "project's test set is never read.", ""]
    found = False
    for exp in EXPERIMENTS:
        path = results_dir(cfg) / f"{exp}.json"
        if not path.exists():
            continue
        found = True
        res = load_json(path)
        title, note, cols = SECTIONS[exp]
        lines += [f"## {title}", "", f"_Last run: {res['ran_at']}._ {note}", ""]
        rows = res["rows"]
        for r in rows:
            if r.get("best_estimator"):
                r["best_estimator"] = algorithm_name(r["best_estimator"])
        lines += _table(rows, cols) + [""]
        if exp == "split" and len(rows) == 2:
            r, t = rows[0], rows[1]
            gap = r["holdout_roc_auc"] - t["holdout_roc_auc"]
            verb = "overstates" if gap > 0 else "does not overstate"
            lines += [f"- The random split {verb} holdout ROC-AUC: {r['holdout_roc_auc']:.4f} vs "
                      f"{t['holdout_roc_auc']:.4f} ({gap:+.4f}) when training on bookings "
                      f"before {t.get('cutoff')} and testing on the ones after.", ""]
        if exp == "threshold":
            fn, fp = m["cost_false_negative"], m["cost_false_positive"]
            lines += [f"- For a calibrated model the cost-optimal threshold is "
                      f"FP / (FP + FN) = {fp / (fp + fn):.2f}.", ""]
    if not found:
        lines += ["No experiment has been run yet.", ""]
    path = resolve_path(cfg, "reports_dir") / "experiments_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def run_experiment(cfg: dict, exp: str, time_budget: float | None = None,
                   budgets=DEFAULT_BUDGETS, families=DEFAULT_FAMILIES) -> list[dict]:
    if exp == "split":
        rows = exp_split(cfg, time_budget)
    elif exp == "duplicates":
        rows = exp_duplicates(cfg, time_budget)
    elif exp == "budget":
        rows = exp_budget(cfg, budgets, families, time_budget)
    elif exp == "threshold":
        rows = exp_threshold(cfg, time_budget)
    else:
        raise ValueError(f"Unknown experiment {exp!r}, choose from {EXPERIMENTS}")
    save_results(cfg, exp, rows)
    write_summary(cfg)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--exp", required=True, choices=[*EXPERIMENTS, "all"])
    p.add_argument("--config", default=None, help="config path (default: config/config.yaml)")
    p.add_argument("--time-budget", type=float, default=None,
                   help="FLAML seconds per search (default: training.automl.time_budget_s); "
                        "for --exp budget this is the per-family budget")
    p.add_argument("--budgets", type=float, nargs="*", default=list(DEFAULT_BUDGETS),
                   help="budget sweep in seconds (--exp budget)")
    p.add_argument("--families", nargs="*", default=list(DEFAULT_FAMILIES),
                   help="FLAML estimators searched one at a time (--exp budget); "
                        "pass --families with no value to skip")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    for exp in EXPERIMENTS if args.exp == "all" else [args.exp]:
        rows = run_experiment(cfg, exp, args.time_budget, args.budgets, args.families)
        logger.info("%s: %d runs logged", exp, len(rows))
    print("Summary written to", resolve_path(cfg, "reports_dir") / "experiments_summary.md")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
