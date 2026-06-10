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
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.utils import (
    ENCODER_PATH,
    FEATURE_COLS,
    FEATURES_CSV,
    MODEL_BASELINE_PATH,
    MODEL_PATH,
    MODEL_WEIGHTED_PATH,
    TARGET_CLASSES,
    get_logger,
)

warnings.filterwarnings("ignore")
log = get_logger(__name__)


# ──────────────────────────────────────────────
# Default hyperparameters (already good baseline)
# ──────────────────────────────────────────────
DEFAULT_PARAMS = {
    "n_estimators": 100,
    "max_depth": 3,
    "learning_rate": 0.1,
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

# Draw class upweight factor.
# Draws are naturally underrepresented (~25% of outcomes) and harder to predict.
# A weight of 2.0 doubles the influence of Draw samples during training.
DRAW_WEIGHT: float = 2.0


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
    df = df[df["tournament_weight"] >= 1.5]
    log.info(f"  {len(df):,} rows after filtering major tournaments, {len(FEATURE_COLS)} features")

    X = df[FEATURE_COLS].values
    y = df["outcome"].astype(int).values  # 0=L, 1=D, 2=W
    sw = _compute_sample_weights(y)       # Draw-boosted sample weights

    # Time-series split (respect temporal ordering)
    tscv = TimeSeriesSplit(n_splits=5)

    if retune:
        log.info("Running Optuna hyperparameter search (this may take a few minutes) …")
        params = _optuna_search(X, y, tscv, n_trials=50)
    else:
        params = DEFAULT_PARAMS.copy()

    # ── Baseline CV (no class weighting) ──
    log.info("Running baseline 5-fold CV (no Draw weighting) …")
    baseline_cv = _cross_validate(X, y, params, tscv, sample_weight=None)

    # ── Weighted CV (Draw upweighted) ──
    log.info(f"Running weighted 5-fold CV (Draw weight = {DRAW_WEIGHT}×) …")
    weighted_cv = _cross_validate(X, y, params, tscv, sample_weight=sw)

    _print_cv_results(weighted_cv, baseline=baseline_cv)

    # ── Train baseline model (no sample weighting) ────────────────────────────
    log.info("Training BASELINE model (no draw weighting) …  → for knockout rounds")
    base_clf_baseline = XGBClassifier(**params)
    base_clf_baseline.fit(X, y)  # uniform sample weights

    log.info("Calibrating baseline model …")
    model_baseline = CalibratedClassifierCV(base_clf_baseline, method="isotonic", cv=5)
    model_baseline.fit(X, y)

    MODEL_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_baseline, MODEL_BASELINE_PATH)
    log.info(f"  Baseline model saved  → {MODEL_BASELINE_PATH}")

    # ── Train weighted model (Draw ×2) ─────────────────────────────────────
    log.info(f"Training WEIGHTED model (Draw weight {DRAW_WEIGHT}×) …  → for group stage")
    base_clf_weighted = XGBClassifier(**params)
    base_clf_weighted.fit(X, y, sample_weight=sw)

    log.info("Calibrating weighted model …")
    model_weighted = CalibratedClassifierCV(base_clf_weighted, method="isotonic", cv=5)
    model_weighted.fit(X, y, sample_weight=sw)

    MODEL_WEIGHTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_weighted, MODEL_WEIGHTED_PATH)
    log.info(f"  Weighted model saved   → {MODEL_WEIGHTED_PATH}")

    # ── Also write baseline to the legacy MODEL_PATH (used by `predict` command) ──
    joblib.dump(model_baseline, MODEL_PATH)
    log.info(f"  Legacy model path updated → {MODEL_PATH}  (baseline)")

    # ── Persist label encoder ──
    le = LabelEncoder().fit(["Loss", "Draw", "Win"])
    joblib.dump(le, ENCODER_PATH)

    return model_baseline, model_weighted


def load_model():
    """Load the legacy model (baseline) from disk. Used by `predict` command."""
    path = MODEL_PATH if MODEL_PATH.exists() else MODEL_BASELINE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found. Run `python main.py train` first."
        )
    return joblib.load(path)


def load_baseline_model():
    """
    Load the baseline model (no draw weighting).
    Intended for knockout-round simulations where draws don't occur.
    """
    if not MODEL_BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"Baseline model not found at {MODEL_BASELINE_PATH}. "
            "Run `python main.py train` first."
        )
    return joblib.load(MODEL_BASELINE_PATH)


def load_weighted_model():
    """
    Load the Draw-weighted model (Draw weight 2×).
    Intended for group-stage simulations where draws give points.
    """
    if not MODEL_WEIGHTED_PATH.exists():
        raise FileNotFoundError(
            f"Weighted model not found at {MODEL_WEIGHTED_PATH}. "
            "Run `python main.py train` first."
        )
    return joblib.load(MODEL_WEIGHTED_PATH)


def calibrate_probabilities(probs: np.ndarray) -> np.ndarray:
    """
    Ensure no win (index 2) or loss (index 0) probability exceeds 85% (0.85).
    Works for both 1D and 2D probability arrays.
    """
    # Convert to 2D array if 1D
    is_1d = probs.ndim == 1
    if is_1d:
        probs_2d = probs.reshape(1, -1)
    else:
        probs_2d = np.copy(probs)

    out = np.copy(probs_2d)
    for i in range(len(out)):
        for idx in [0, 2]:
            if out[i, idx] > 0.85:
                excess = out[i, idx] - 0.85
                out[i, idx] = 0.85
                other_indices = [k for k in range(3) if k != idx]
                sum_other = out[i, other_indices].sum()
                if sum_other > 0:
                    out[i, other_indices] += (out[i, other_indices] / sum_other) * excess
                else:
                    out[i, other_indices] = np.array([excess / 2.0, excess / 2.0])
                    
    if is_1d:
        return out[0]
    return out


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
    probs = calibrate_probabilities(probs)
    return {
        TARGET_CLASSES[0]: float(probs[0]),
        TARGET_CLASSES[1]: float(probs[1]),
        TARGET_CLASSES[2]: float(probs[2]),
    }


# ──────────────────────────────────────────────
# Cross-validation helpers
# ──────────────────────────────────────────────

def _compute_sample_weights(y: np.ndarray, draw_weight: float = DRAW_WEIGHT) -> np.ndarray:
    """
    Build a per-sample weight array that upweights Draw samples.

    Parameters
    ----------
    y            : label array  (0=Loss, 1=Draw, 2=Win)
    draw_weight  : multiplier applied to all Draw samples (default: DRAW_WEIGHT)

    Returns
    -------
    weights : float array of same length as y, where w[i] = draw_weight if y[i]==1 else 1.0
    """
    weights = np.ones(len(y), dtype=np.float64)
    weights[y == 1] = draw_weight
    return weights


def _cross_validate(
    X, y, params: dict, tscv: TimeSeriesSplit,
    sample_weight: np.ndarray | None = None,
) -> dict:
    """
    Run 5-fold time-series CV and collect:
      - per-fold accuracy, log-loss, per-class precision & recall
      - a cumulative confusion matrix (all out-of-fold predictions stacked)

    Parameters
    ----------
    sample_weight : optional per-sample weights passed to clf.fit().
                    When None, all samples are weighted equally.
    """
    fold_results = []
    all_preds, all_true = [], []

    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        sw_tr = sample_weight[tr_idx] if sample_weight is not None else None

        clf = XGBClassifier(**params)
        clf.fit(
            X_tr, y_tr,
            sample_weight=sw_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        probs = clf.predict_proba(X_val)
        preds = np.argmax(probs, axis=1)

        # Per-class precision & recall (labels 0=L, 1=D, 2=W)
        prec, rec, _, _ = precision_recall_fscore_support(
            y_val, preds, labels=[0, 1, 2], zero_division=0
        )

        fold_results.append(
            {
                "fold": fold,
                "accuracy": accuracy_score(y_val, preds),
                "log_loss": log_loss(y_val, probs),
                "n_val": len(y_val),
                # per-class lists: index 0=L, 1=D, 2=W
                "precision": prec.tolist(),
                "recall":    rec.tolist(),
            }
        )
        all_preds.extend(preds.tolist())
        all_true.extend(y_val.tolist())

    cm = confusion_matrix(all_true, all_preds, labels=[0, 1, 2])
    return {"folds": fold_results, "confusion_matrix": cm}


# Class label display order: index 0→L, 1→D, 2→W
_CLASS_NAMES = ["Loss (L)", "Draw (D)", "Win (W)"]
_CLASS_SHORT = ["L", "D", "W"]


def _print_cv_results(cv: dict, baseline: dict | None = None):
    """
    Pretty-print fold metrics, per-class precision/recall, confusion matrix,
    and (optionally) a side-by-side baseline vs weighted comparison panel.

    Parameters
    ----------
    cv       : results from the Draw-weighted CV run.
    baseline : results from the unweighted baseline run (for comparison).
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    results = cv["folds"]
    cm      = cv["confusion_matrix"]

    # ── 1. Per-fold accuracy table (weighted run) ──────────────────────────
    fold_table = Table(
        title=f"5-Fold Time-Series CV  [dim](Draw weight = {DRAW_WEIGHT}×, {len(FEATURE_COLS)} features)[/dim]",
        style="bold cyan",
    )
    fold_table.add_column("Fold",     justify="center", style="dim")
    fold_table.add_column("Accuracy", justify="right")
    fold_table.add_column("Log-Loss", justify="right")
    fold_table.add_column("Val Size", justify="right", style="dim")

    accs, lls = [], []
    for r in results:
        fold_table.add_row(
            str(r["fold"]),
            f"{r['accuracy']:.4f}",
            f"{r['log_loss']:.4f}",
            str(r["n_val"]),
        )
        accs.append(r["accuracy"])
        lls.append(r["log_loss"])

    fold_table.add_section()
    fold_table.add_row(
        "[bold]Mean[/bold]",
        f"[bold]{np.mean(accs):.4f} ± {np.std(accs):.4f}[/bold]",
        f"[bold]{np.mean(lls):.4f} ± {np.std(lls):.4f}[/bold]",
        "",
    )
    console.print(fold_table)

    # ── 2. Per-class precision & recall (mean across folds) ────────────────
    pr_table = Table(
        title="Per-Class Metrics (mean ± std across 5 folds)",
        style="bold magenta",
    )
    pr_table.add_column("Class",     justify="left")
    pr_table.add_column("Precision", justify="right")
    pr_table.add_column("Recall",    justify="right")

    for cls_idx, cls_name in enumerate(_CLASS_NAMES):
        precs = [r["precision"][cls_idx] for r in results]
        recs  = [r["recall"][cls_idx]    for r in results]
        pr_table.add_row(
            f"[bold]{cls_name}[/bold]",
            f"{np.mean(precs):.4f} ± {np.std(precs):.4f}",
            f"{np.mean(recs):.4f}  ± {np.std(recs):.4f}",
        )

    console.print(pr_table)

    # ── 3. Confusion matrix ─────────────────────────────────────────────────
    cm_table = Table(
        title="Confusion Matrix (out-of-fold, rows=Actual, cols=Predicted)",
        style="bold yellow",
    )
    cm_table.add_column("Actual \\ Pred", justify="left", style="bold")
    for short in _CLASS_SHORT:
        cm_table.add_column(short, justify="right")

    row_styles = ["red", "blue", "green"]
    for i, cls_name in enumerate(_CLASS_NAMES):
        cm_table.add_row(
            f"[{row_styles[i]}]{cls_name}[/{row_styles[i]}]",
            *[str(cm[i, j]) for j in range(3)],
        )

    console.print(cm_table)
    console.print(
        Panel(
            f"  Overall OOF Accuracy: [bold green]{(np.trace(cm) / cm.sum()):.4f}[/bold green]  "
            f"  Total predictions: [bold]{cm.sum()}[/bold]",
            title="Summary",
            border_style="cyan",
        )
    )

    # ── 4. Baseline vs Weighted comparison ────────────────────────────────
    if baseline is None:
        return

    cmp_table = Table(
        title=f"Baseline vs Draw-Weighted ({DRAW_WEIGHT}×) — Δ = weighted − baseline",
        style="bold white",
        header_style="bold",
    )
    cmp_table.add_column("Metric",           justify="left",  style="bold")
    cmp_table.add_column("Baseline",         justify="right", style="dim")
    cmp_table.add_column(f"Weighted ({DRAW_WEIGHT}×)", justify="right")
    cmp_table.add_column("Δ",               justify="right")

    def _delta_str(new: float, old: float, higher_better: bool = True) -> str:
        d = new - old
        sign = "+" if d >= 0 else ""
        color = "green" if (d > 0) == higher_better else "red"
        return f"[{color}]{sign}{d:.4f}[/{color}]"

    b_folds = baseline["folds"]
    w_folds = cv["folds"]

    b_acc = np.mean([r["accuracy"] for r in b_folds])
    w_acc = np.mean([r["accuracy"] for r in w_folds])
    b_ll  = np.mean([r["log_loss"] for r in b_folds])
    w_ll  = np.mean([r["log_loss"] for r in w_folds])

    cmp_table.add_row(
        "Accuracy (OOF mean)",
        f"{b_acc:.4f}", f"{w_acc:.4f}",
        _delta_str(w_acc, b_acc, higher_better=True),
    )
    cmp_table.add_row(
        "Log-Loss (OOF mean)",
        f"{b_ll:.4f}", f"{w_ll:.4f}",
        _delta_str(w_ll, b_ll, higher_better=False),
    )
    cmp_table.add_section()

    for cls_idx, cls_name in enumerate(_CLASS_NAMES):
        b_rec = np.mean([r["recall"][cls_idx]    for r in b_folds])
        w_rec = np.mean([r["recall"][cls_idx]    for r in w_folds])
        b_prc = np.mean([r["precision"][cls_idx] for r in b_folds])
        w_prc = np.mean([r["precision"][cls_idx] for r in w_folds])
        cmp_table.add_row(
            f"{cls_name} Recall",
            f"{b_rec:.4f}", f"{w_rec:.4f}",
            _delta_str(w_rec, b_rec, higher_better=True),
        )
        cmp_table.add_row(
            f"{cls_name} Precision",
            f"{b_prc:.4f}", f"{w_prc:.4f}",
            _delta_str(w_prc, b_prc, higher_better=True),
        )
        if cls_idx < len(_CLASS_NAMES) - 1:
            cmp_table.add_section()

    console.print(cmp_table)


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
