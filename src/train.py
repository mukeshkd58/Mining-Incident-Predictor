"""
train.py
--------
Model training pipeline for the Mining Incident Severity Predictor.

Key design decisions:
  - TimeSeriesSplit: prevents data leakage (future incidents can't inform past predictions).
  - XGBoost: handles class imbalance via scale_pos_weight, robust to noisy features.
  - Logistic Regression: baseline that HSE managers can understand.

Author: Mukesh Kumar
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "data"
CLEAN_FILE = DATA_DIR / "msha_accidents_clean.csv"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     400,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "eval_metric":      "logloss",   # use_label_encoder removed — deprecated in XGBoost 2.0
    "random_state":     42,
    "n_jobs":           -1,
}

N_SPLITS = 5   # TimeSeriesSplit folds


def load_feature_matrix() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the clean dataset and apply feature engineering.
    Returns X (features) and y (target).
    """
    from feature_engineering import build_features, ALL_FEATURES

    print("[INFO] Loading clean data …")
    df = pd.read_csv(CLEAN_FILE, parse_dates=["ACCIDENT_DT"])
    df.sort_values("ACCIDENT_DT", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print("[INFO] Building feature matrix …")
    df_feat = build_features(df, fit=True)

    y = df_feat["TARGET"]
    X = df_feat[[c for c in ALL_FEATURES if c in df_feat.columns]]
    print(f"[INFO] X shape: {X.shape} | Class balance: {y.mean():.2%} LTI")
    return X, y


def train_xgboost(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Train XGBoost with TimeSeriesSplit cross-validation.

    Why TimeSeriesSplit?
    -------------------
    Mining records are chronologically ordered.  Standard k-fold randomly
    shuffles folds, so a model could train on incidents from 2020 to predict
    incidents from 2015 — a form of data leakage.  TimeSeriesSplit always
    keeps the test fold strictly *after* the training fold, mirroring a real
    deployment where we predict future incidents from historical data.
    """
    print("\n[TRAIN] XGBoost with TimeSeriesSplit …")
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)

    # Compute class weight to handle imbalance
    pos_weight = (y == 0).sum() / (y == 1).sum()
    params = {**XGB_PARAMS, "scale_pos_weight": pos_weight}

    oof_preds = np.zeros(len(y))
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = XGBClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        preds = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = preds

        auc = roc_auc_score(y_val, preds)
        f1  = f1_score(y_val, (preds >= 0.5).astype(int))
        fold_metrics.append({"fold": fold, "auc": auc, "f1": f1})
        print(f"  Fold {fold}: AUC={auc:.4f}  F1={f1:.4f}")

    avg_auc = np.mean([m["auc"] for m in fold_metrics])
    avg_f1  = np.mean([m["f1"]  for m in fold_metrics])
    print(f"[XGBoost] CV avg → AUC={avg_auc:.4f}  F1={avg_f1:.4f}")

    # Retrain on full data
    print("[TRAIN] Retraining XGBoost on full dataset …")
    final_model = XGBClassifier(**params)
    final_model.fit(X, y, verbose=False)

    # ── Save in native XGBoost JSON format (version-safe) ─────────────────────
    # joblib/pickle encodes the Python-level XGBClassifier object whose internal
    # attribute set changes across XGBoost versions (e.g. use_label_encoder was
    # removed in 2.0).  Native JSON serialisation stores only the Booster weights
    # and config, making the file loadable by any XGBoost >= 1.6 without errors.
    model_path = str(MODELS_DIR / "xgboost_model.json")
    final_model.save_model(model_path)
    print(f"[INFO] XGBoost saved (native JSON) → {model_path}")

    return final_model, fold_metrics


def train_logistic_regression(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Train Logistic Regression as a transparent baseline.
    Features are scaled (required for LR convergence).
    """
    print("\n[TRAIN] Logistic Regression baseline …")
    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    scaler = StandardScaler()

    oof_preds = np.zeros(len(y))
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr_filled = X.iloc[train_idx].fillna(X.iloc[train_idx].median())
        X_val_filled = X.iloc[val_idx].fillna(X.iloc[train_idx].median())
        X_tr_s = scaler.fit_transform(X_tr_filled)
        X_val_s = scaler.transform(X_val_filled)
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        lr.fit(X_tr_s, y_tr)
        preds = lr.predict_proba(X_val_s)[:, 1]
        oof_preds[val_idx] = preds

        auc = roc_auc_score(y_val, preds)
        f1  = f1_score(y_val, (preds >= 0.5).astype(int))
        fold_metrics.append({"fold": fold, "auc": auc, "f1": f1})
        print(f"  Fold {fold}: AUC={auc:.4f}  F1={f1:.4f}")

    avg_auc = np.mean([m["auc"] for m in fold_metrics])
    avg_f1  = np.mean([m["f1"]  for m in fold_metrics])
    print(f"[LR] CV avg → AUC={avg_auc:.4f}  F1={avg_f1:.4f}")

    # Retrain on full data
    scaler_full = StandardScaler()
    X_scaled = scaler_full.fit_transform(X.fillna(X.median()))
    lr_final = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr_final.fit(X_scaled, y)

    joblib.dump(lr_final,    MODELS_DIR / "logreg_model.pkl")
    joblib.dump(scaler_full, MODELS_DIR / "scaler.pkl")
    print(f"[INFO] LR + scaler saved → {MODELS_DIR}")

    return lr_final, fold_metrics


def save_training_report(xgb_metrics: list, lr_metrics: list) -> None:
    """Persist CV metrics as JSON for the evaluate.py and README."""
    report = {
        "xgboost": {
            "avg_auc": round(np.mean([m["auc"] for m in xgb_metrics]), 4),
            "avg_f1":  round(np.mean([m["f1"]  for m in xgb_metrics]), 4),
            "folds":   xgb_metrics,
        },
        "logistic_regression": {
            "avg_auc": round(np.mean([m["auc"] for m in lr_metrics]), 4),
            "avg_f1":  round(np.mean([m["f1"]  for m in lr_metrics]), 4),
            "folds":   lr_metrics,
        },
    }
    out_path = MODELS_DIR / "training_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[INFO] Training report saved → {out_path}")


def run_training() -> None:
    X, y = load_feature_matrix()
    xgb_model,  xgb_metrics = train_xgboost(X, y)
    lr_model,   lr_metrics  = train_logistic_regression(X, y)
    save_training_report(xgb_metrics, lr_metrics)
    print("\n✅ Training complete. Models saved to /models/")


if __name__ == "__main__":
    run_training()
