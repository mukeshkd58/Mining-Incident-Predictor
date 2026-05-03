"""
evaluate.py
-----------
Full model evaluation: metrics, confusion matrix, ROC curve, SHAP analysis.
Generates plots saved to /models/ directory.

Author: Mukesh Kumar
"""

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR   = ROOT / "data"

# ── Plotting style ─────────────────────────────────────────────────────────────
PALETTE = {"primary": "#E84040", "secondary": "#1C2B4A", "accent": "#F5A623", "bg": "#F7F8FA"}
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans"})


def load_artifacts():
    """Load trained model, scaler, and feature-engineered data."""
    from feature_engineering import build_features, ALL_FEATURES

    df = pd.read_csv(DATA_DIR / "msha_accidents_clean.csv", parse_dates=["ACCIDENT_DT"])
    df.sort_values("ACCIDENT_DT", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df_feat = build_features(df, fit=False)

    y = df_feat["TARGET"]
    X = df_feat[[c for c in ALL_FEATURES if c in df_feat.columns]]

    # Use last 20 % as hold-out test set (chronological split)
    split = int(len(X) * 0.80)
    X_test, y_test = X.iloc[split:], y.iloc[split:]

    # ── Load via native XGBoost JSON (version-safe) ────────────────────────────
    # joblib.load() deserialises a Python XGBClassifier frozen at training-time.
    # Newer XGBoost drops attributes like use_label_encoder → AttributeError on
    # predict_proba.  Native save_model / load_model stores only Booster weights
    # + config, forward-compatible across all XGBoost >= 1.6.
    from xgboost import XGBClassifier as _XGBClassifier
    model_json = MODELS_DIR / "xgboost_model.json"
    model_pkl  = MODELS_DIR / "xgboost_model.pkl"
    xgb_model = _XGBClassifier()
    if model_json.exists():
        xgb_model.load_model(str(model_json))
    elif model_pkl.exists():
        import warnings as _w
        _w.warn(
            "Found xgboost_model.pkl (old pickle format). "
            "Re-run  python src/train.py  to generate xgboost_model.json.",
            UserWarning,
        )
        xgb_model = joblib.load(model_pkl)
    else:
        raise FileNotFoundError(
            "No trained XGBoost model found. Run  python src/train.py  first."
        )
    return xgb_model, X_test, y_test, X.columns.tolist()


def print_metrics(y_true, y_pred, y_prob, model_name: str) -> dict:
    """Print and return a dict of classification metrics."""
    print(f"\n{'='*55}")
    print(f"  {model_name} — Hold-out Evaluation")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, target_names=["Non-LTI", "LTI"]))

    metrics = {
        "accuracy":  round(accuracy_score(y_true, y_pred),  4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall":    round(recall_score(y_true, y_pred),    4),
        "f1":        round(f1_score(y_true, y_pred),        4),
        "roc_auc":   round(roc_auc_score(y_true, y_prob),   4),
    }
    for k, v in metrics.items():
        print(f"  {k:<12}: {v}")
    return metrics


def plot_confusion_matrix(y_true, y_pred, title: str, save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Non-LTI", "LTI"])
    disp.plot(ax=ax, colorbar=False, cmap="RdYlGn_r")
    ax.set_title(title, fontsize=13, fontweight="bold", color=PALETTE["secondary"])
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved → {save_path}")


def plot_roc_curve(y_true, y_prob, save_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color=PALETTE["primary"], lw=2, label=f"XGBoost (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — LTI Prediction", fontweight="bold", color=PALETTE["secondary"])
    ax.legend(loc="lower right")
    ax.set_facecolor(PALETTE["bg"])
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] ROC curve saved → {save_path}")


def plot_shap_summary(model, X_test: pd.DataFrame, save_path: Path) -> None:
    """Generate SHAP beeswarm summary plot with business-friendly labels."""
    print("[INFO] Computing SHAP values (this may take ~30 s) …")
    sample = X_test.sample(min(3000, len(X_test)), random_state=42)

    # ── Data validation: ensure all columns are numeric ────────────────────────
    # SHAP's C extension crashes silently or raises cryptic errors if any column
    # is still object/string dtype.  Force-cast everything and fill NaNs.
    non_numeric = [c for c in sample.columns if sample[c].dtype == object]
    if non_numeric:
        print(f"[WARN] Non-numeric columns found, coercing: {non_numeric}")
        for col in non_numeric:
            sample[col] = pd.to_numeric(sample[col], errors="coerce")
    sample = sample.fillna(0)

    # ── XGBoost 2.x / SHAP compatibility: fix base_score bracket notation ──────
    # XGBoost 2.x serialises base_score as '[5E-1]' in its internal config JSON.
    # SHAP's XGBTreeModelLoader calls float(base_score) → ValueError.
    # Fix: strip brackets in the Booster's live C++ config via load_config(),
    # so every subsequent save_config() call (Python or C layer) returns a clean
    # parseable float string.
    import json as _json
    booster = model.get_booster()
    try:
        _cfg = _json.loads(booster.save_config())
        _bs  = _cfg["learner"]["learner_model_param"].get("base_score", "0.5")
        if isinstance(_bs, str) and _bs.startswith("[") and _bs.endswith("]"):
            _cfg["learner"]["learner_model_param"]["base_score"] = _bs[1:-1]
            booster.load_config(_json.dumps(_cfg))
            print("[INFO] base_score bracket notation patched for SHAP compatibility.")
    except Exception as _e:
        print(f"[WARN] base_score patch skipped ({_e}). SHAP may still work.")

    explainer  = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(sample)   # shape: (n_samples, n_features)

    # Readable feature labels
    label_map = {
        "INCIDENT_TYPE":         "Incident Type",
        "COMMODITY":             "Mine Commodity",
        "MINE_TYPE":             "Mine Type",
        "CLASSIFICATION":        "Work Classification",
        "SHIFT_CAT":             "Shift (Day/Aft/Night)",
        "BODY_PART":             "Body Part Injured",
        "NATURE_OF_INJURY":      "Nature of Injury",
        "EXPERIENCE_TOTAL_YRS":  "Total Experience (yrs)",
        "EXPERIENCE_AT_MINE_YRS":"Experience at Mine (yrs)",
        "HOUR_OF_DAY":           "Hour of Day",
        "DAYS_LOST":             "Days Lost",
        "YEAR":                  "Year",
        "MONTH":                 "Month",
        "DAY_OF_WEEK":           "Day of Week",
        "IS_WEEKEND":            "Weekend Flag",
        "EXP_BUCKET":            "Experience Bucket",
        "IS_NIGHT_SHIFT":        "Night Shift Flag",
    }
    sample_relabelled = sample.rename(columns=label_map)

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.summary_plot(
        shap_values,
        sample_relabelled,
        show=False,
        plot_type="dot",
        max_display=15,
        color_bar_label="Feature value (low → high)",
    )
    plt.title("SHAP Feature Importance — LTI Prediction", fontsize=13,
              fontweight="bold", color=PALETTE["secondary"], pad=14)
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] SHAP summary plot saved → {save_path}")


def plot_feature_importance_bar(model, feature_names: list, save_path: Path) -> None:
    """XGBoost gain-based feature importance bar chart."""
    imp = model.feature_importances_
    df_imp = (
        pd.DataFrame({"feature": feature_names, "importance": imp})
        .sort_values("importance", ascending=False)
        .head(15)
    )

    label_map = {
        "INCIDENT_TYPE":         "Incident Type",
        "COMMODITY":             "Mine Commodity",
        "MINE_TYPE":             "Mine Type",
        "CLASSIFICATION":        "Work Classification",
        "SHIFT_CAT":             "Shift",
        "BODY_PART":             "Body Part",
        "NATURE_OF_INJURY":      "Nature of Injury",
        "EXPERIENCE_TOTAL_YRS":  "Total Experience",
        "EXPERIENCE_AT_MINE_YRS":"Mine Experience",
        "HOUR_OF_DAY":           "Hour of Day",
        "DAYS_LOST":             "Days Lost",
        "YEAR":                  "Year",
        "MONTH":                 "Month",
        "DAY_OF_WEEK":           "Day of Week",
        "IS_WEEKEND":            "Weekend",
        "EXP_BUCKET":            "Exp. Bucket",
        "IS_NIGHT_SHIFT":        "Night Shift",
    }
    df_imp["label"] = df_imp["feature"].map(label_map).fillna(df_imp["feature"])

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(df_imp["label"][::-1], df_imp["importance"][::-1],
                   color=PALETTE["primary"], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("XGBoost Feature Importance (gain)", fontsize=11)
    ax.set_title("Top-15 Predictors of LTI Severity", fontsize=13,
                 fontweight="bold", color=PALETTE["secondary"])
    ax.set_facecolor(PALETTE["bg"])
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Feature importance bar chart saved → {save_path}")


def run_evaluation() -> None:
    model, X_test, y_test, feature_names = load_artifacts()

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.50).astype(int)

    metrics = print_metrics(y_test, y_pred, y_prob, "XGBoost")

    plot_confusion_matrix(y_test, y_pred,
                          "Confusion Matrix — XGBoost",
                          MODELS_DIR / "confusion_matrix.png")

    plot_roc_curve(y_test, y_prob, MODELS_DIR / "roc_curve.png")

    plot_feature_importance_bar(model, feature_names,
                                MODELS_DIR / "feature_importance.png")

    plot_shap_summary(model, X_test, MODELS_DIR / "shap_summary.png")

    print("\n✅ Evaluation complete. All plots saved to /models/")
    return metrics


if __name__ == "__main__":
    run_evaluation()
