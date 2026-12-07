"""Baseline models that set the bar for AutoML, scored with the project metric.

- DummyClassifier (always predicts the base rate) -> ROC-AUC 0.5 floor
- LogisticRegression on the full preprocessing pipeline -> simple, honest baseline

Both are fit on the fit part of train and scored on the validation part (see
src.data.train_validation_split). The test set is not used here.

Run from the project root (after the split):
    python -m src.baseline
"""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import load_config, resolve_path
from src.data import load_fit_validation, save_json
from src.features import build_preprocessor, split_xy
from src.metrics import PRIMARY_METRIC, metrics_from_config, save_eval_plots

logger = logging.getLogger(__name__)


def evaluate_baselines(cfg: dict) -> dict:
    train, valid = load_fit_validation(cfg)
    X_train, y_train = split_xy(train, cfg)
    X_val, y_val = split_xy(valid, cfg)
    seed = cfg["project"]["random_seed"]

    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=seed),
    }
    results = {}
    preds = pd.DataFrame({"y_true": y_val.to_numpy()})
    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor(cfg, train)), ("model", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        results[name] = metrics_from_config(y_val, proba, cfg)
        preds[name] = proba
        save_eval_plots(
            y_val, proba, cfg["metric"]["threshold"], resolve_path(cfg, "figures_dir"), name
        )
        logger.info("%s: %s = %.4f", name, PRIMARY_METRIC, results[name][PRIMARY_METRIC])

    out = {"primary_metric": PRIMARY_METRIC, "evaluated_on": "validation",
           "fit_rows": int(len(train)), "validation_rows": int(len(valid)), "models": results}
    metrics_dir = resolve_path(cfg, "metrics_dir")
    save_json(out, metrics_dir / "baseline_metrics.json")
    # Validation probabilities, so the model's ROC chart can show the baseline curve too.
    preds.to_csv(metrics_dir / "baseline_validation_predictions.csv", index=False)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    res = evaluate_baselines(load_config())
    for name, m in res["models"].items():
        print(f"{name:22s} ROC-AUC={m['roc_auc']:.4f}  F1={m['f1']:.4f}  "
              f"recall={m['recall']:.4f}  precision={m['precision']:.4f}")
