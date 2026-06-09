"""
train.py — XGBoost match-outcome model: training, evaluation, and persistence.

Usage:
    python main.py train [--retune]
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    log_loss,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.utils import (
    ENCODER_PATH,
    FEATURE_COLS,
    FEATURES_CSV,
    MODEL_PATH,
    TARGET_CLASSES,
    get_logger,
)

warnings.filterwarnings("ignore")
log = get_logger(__name__)


# ──────────────────────────────────────────────
# Default hyperparameters (already good baseline)
# ──────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators": 500,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.05,
    "reg_lambda": 1.0,
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": 42,
    "n_jobs": -1,
    "tree_method": "hist",
}


# ──────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────

def train(features_path: Path = FEATURES_CSV, retune: bool = False):
    """
    Train XGBoost on the feature matrix and save model + encoder.

    Parameters
    ----------
    features_path : Path to features.csv produced by features.py.
    retune        : If True, run Optuna hyperparameter search first.
    """
    log.info("Loading features …")
    df = pd.read_csv(features_path)
    df = df.dropna(subset=FEATURE_COLS + ["outcome"])
    log.info(f"  {len(df):,} rows, {len(FEATURE_COLS)} features")

    X = df[FEATURE_COLS].values
    y = df["outcome"].astype(int).values  # 0=L, 1=D, 2=W

    # Time-series split (respect temporal ordering)
    tscv = TimeSeriesSplit(n_splits=5)

    if retune:
        log.info("Running Optuna hyperparameter search (this may take a few minutes) …")
        params = _optuna_search(X, y, tscv, n_trials=50)
    else:
        params = DEFAULT_PARAMS.copy()

    # ── Cross-validation evaluation ──
    log.info("Running time-series cross-validation …")
    cv_results = _cross_validate(X, y, params, tscv)
    _print_cv_results(cv_results)

    # ── Full-data train + calibration ──
    log.info("Training final model on full data …")
    base_clf = XGBClassifier(**params)
    base_clf.fit(X, y)

    log.info("Calibrating probabilities (isotonic regression, 5-fold) …")
    calibrated = CalibratedClassifierCV(base_clf, method="isotonic", cv=5)
    calibrated.fit(X, y)

    # ── Persist ──
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated, MODEL_PATH)
    log.info(f"  Model saved → {MODEL_PATH}")

    # Save a label encoder for display
    le = LabelEncoder().fit(["Loss", "Draw", "Win"])
    joblib.dump(le, ENCODER_PATH)

    return calibrated


def load_model():
    """Load trained model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. "
            "Run `python main.py train` first."
        )
    return joblib.load(MODEL_PATH)


def predict_match(
    model,
    feature_dict: dict,
) -> dict[str, float]:
    """
    Predict match outcome probabilities.

    Returns
    -------
    {
        "Win": 0.62,
        "Draw": 0.21,
        "Loss": 0.17,
    }
    For the *first* team supplied to get_match_features().
    """
    row = pd.DataFrame([feature_dict])[FEATURE_COLS].fillna(0)
    probs = model.predict_proba(row)[0]  # [P(Loss), P(Draw), P(Win)]
    return {
        TARGET_CLASSES[0]: float(probs[0]),
        TARGET_CLASSES[1]: float(probs[1]),
        TARGET_CLASSES[2]: float(probs[2]),
    }


# ──────────────────────────────────────────────
# Cross-validation helpers
# ──────────────────────────────────────────────

def _cross_validate(X, y, params: dict, tscv: TimeSeriesSplit) -> list[dict]:
    results = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]

        clf = XGBClassifier(**params)
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        probs = clf.predict_proba(X_val)
        preds = np.argmax(probs, axis=1)

        results.append(
            {
                "fold": fold,
                "accuracy": accuracy_score(y_val, preds),
                "log_loss": log_loss(y_val, probs),
                "n_val": len(y_val),
            }
        )
    return results


def _print_cv_results(results: list[dict]):
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Cross-Validation Results", style="bold cyan")
    table.add_column("Fold", justify="center")
    table.add_column("Accuracy", justify="right")
    table.add_column("Log-Loss", justify="right")
    table.add_column("Val Size", justify="right")

    accs, lls = [], []
    for r in results:
        table.add_row(
            str(r["fold"]),
            f"{r['accuracy']:.4f}",
            f"{r['log_loss']:.4f}",
            str(r["n_val"]),
        )
        accs.append(r["accuracy"])
        lls.append(r["log_loss"])

    table.add_section()
    table.add_row(
        "[bold]Mean[/bold]",
        f"[bold]{np.mean(accs):.4f}[/bold]",
        f"[bold]{np.mean(lls):.4f}[/bold]",
        "",
    )
    console.print(table)


# ──────────────────────────────────────────────
# Optuna hyperparameter search
# ──────────────────────────────────────────────

def _optuna_search(X, y, tscv: TimeSeriesSplit, n_trials: int = 50) -> dict:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0),
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        lls = []
        for tr_idx, val_idx in tscv.split(X):
            clf = XGBClassifier(**params)
            clf.fit(X[tr_idx], y[tr_idx], verbose=False)
            probs = clf.predict_proba(X[val_idx])
            lls.append(log_loss(y[val_idx], probs))
        return float(np.mean(lls))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best.update(
        {
            "objective": "multi:softprob",
            "num_class": 3,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist",
        }
    )
    log.info(f"  Best log-loss: {study.best_value:.4f}  params: {best}")
    return best
