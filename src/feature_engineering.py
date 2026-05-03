"""
feature_engineering.py
-----------------------
Transforms cleaned MSHA data into model-ready features.
All transformations are deterministic and reproducible.

Author: Mukesh Kumar
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Feature lists (used by train.py and app.py) ────────────────────────────────
CATEGORICAL_FEATURES = [
    "INCIDENT_TYPE",
    "COMMODITY",
    "MINE_TYPE",
    "CLASSIFICATION",
    "SHIFT_CAT",
    "BODY_PART",
    "NATURE_OF_INJURY",
]

NUMERIC_FEATURES = [
    "EXPERIENCE_TOTAL_YRS",
    "EXPERIENCE_AT_MINE_YRS",
    "HOUR_OF_DAY",
    # DAYS_LOST removed — it is target leakage: DAYS_LOST > 0 definitionally
    # means the incident IS an LTI, giving the model a perfect shortcut that
    # collapses to 0 % in the app (where DAYS_LOST is always 0 at prediction time).
    "YEAR",
    "MONTH",
    "DAY_OF_WEEK",
    "IS_WEEKEND",
    "EXP_BUCKET",
    "IS_NIGHT_SHIFT",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract year, month, day-of-week, weekend flag from ACCIDENT_DT."""
    df = df.copy()
    if "ACCIDENT_DT" in df.columns:
        dt = pd.to_datetime(df["ACCIDENT_DT"])
        df["YEAR"]        = dt.dt.year
        df["MONTH"]       = dt.dt.month
        df["DAY_OF_WEEK"] = dt.dt.dayofweek          # 0=Mon … 6=Sun
        df["IS_WEEKEND"]  = (dt.dt.dayofweek >= 5).astype(int)
    return df


def create_experience_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bucket total experience into ordinal risk tiers.
    Research shows <2 yrs and >30 yrs have elevated injury rates.
    """
    bins   = [-1, 1, 5, 15, 30, 999]
    labels = [0, 1, 2, 3, 4]          # 0=<1yr (highest risk) … 4=very senior
    df = df.copy()
    df["EXP_BUCKET"] = pd.cut(
        df["EXPERIENCE_TOTAL_YRS"].fillna(0),
        bins=bins, labels=labels
    ).astype(int)
    return df


def create_shift_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map free-text SHIFT to ordinal and flag night shift (known risk factor)."""
    shift_map = {"DAY": 0, "AFTERNOON": 1, "NIGHT": 2}
    df = df.copy()
    df["SHIFT_CAT"]    = df["SHIFT"].map(shift_map).fillna(0).astype(int)
    df["IS_NIGHT_SHIFT"] = (df["SHIFT_CAT"] == 2).astype(int)
    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Label-encode categorical features.
    When fit=True (training), encoders are saved to disk.
    When fit=False (inference), saved encoders are loaded.
    """
    df = df.copy()
    encoders = {}

    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "UNKNOWN"
        enc_path = MODELS_DIR / f"le_{col}.pkl"

        if fit:
            le = LabelEncoder()
            # Add "UNKNOWN" class to handle unseen labels at inference
            values = df[col].fillna("UNKNOWN").astype(str).tolist() + ["UNKNOWN"]
            le.fit(values)
            df[col] = le.transform(df[col].fillna("UNKNOWN").astype(str))
            joblib.dump(le, enc_path)
        else:
            le = joblib.load(enc_path)
            def safe_transform(val):
                val = str(val).upper() if pd.notna(val) else "UNKNOWN"
                return le.transform([val])[0] if val in le.classes_ else le.transform(["UNKNOWN"])[0]
            df[col] = df[col].apply(safe_transform)

        encoders[col] = le

    return df, encoders


def build_features(df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
    """
    Full feature engineering pipeline.

    Parameters
    ----------
    df  : cleaned DataFrame from preprocessing.py
    fit : True during training (fits encoders), False during inference

    Returns
    -------
    DataFrame containing ALL_FEATURES + TARGET (if present)
    """
    df = create_temporal_features(df)
    df = create_experience_bucket(df)
    df = create_shift_features(df)
    df, _ = encode_categoricals(df, fit=fit)

    # Select only model features + target
    keep_cols = [c for c in ALL_FEATURES if c in df.columns]
    if "TARGET" in df.columns:
        keep_cols = ["TARGET", "ACCIDENT_DT"] + keep_cols if "ACCIDENT_DT" in df.columns else ["TARGET"] + keep_cols

    return df[keep_cols]


if __name__ == "__main__":
    from preprocessing import run_preprocessing
    df_clean = run_preprocessing()
    df_feat  = build_features(df_clean, fit=True)
    print(df_feat.head())
    print(f"\nFeature matrix shape: {df_feat.shape}")
    print(f"Target distribution:\n{df_feat['TARGET'].value_counts(normalize=True).round(3)}")
