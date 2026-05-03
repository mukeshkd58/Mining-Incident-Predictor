"""
preprocessing.py
----------------
Data loading, cleaning, and preparation for the Mining Incident Severity Predictor.
Handles both real MSHA data (if available) and realistic simulated data.

Author: Mukesh Kumar
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_FILE = DATA_DIR / "msha_accidents.csv"
CLEAN_FILE = DATA_DIR / "msha_accidents_clean.csv"

# Target classes (degree of injury → binary)
LTI_LABELS = {
    "DAYS AWAY FROM WORK ONLY",
    "DAYS AWAY FROM WORK AND RESTRICTED WORK ACTIVITY",
    "DAYS RESTRICTED WORK ACTIVITY ONLY",
    "PERMANENT DISABILITY",
    "FATALITY",
}


def generate_synthetic_msha(n_rows: int = 220_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a synthetic dataset that closely mirrors the real MSHA
    Accidents & Injuries database schema and statistical distributions.
    Used when the live dataset is not available locally.
    """
    rng = np.random.default_rng(seed)

    # ── Temporal columns ───────────────────────────────────────────────────────
    start = pd.Timestamp("2000-01-01")
    end   = pd.Timestamp("2023-12-31")
    days_range = (end - start).days
    accident_dates = pd.to_datetime(
        rng.integers(0, days_range, size=n_rows), unit="D", origin=start
    )

    # ── Categorical pools (reflecting real MSHA distributions) ─────────────────
    degree_of_injury = rng.choice(
        [
            "DAYS AWAY FROM WORK ONLY",
            "DAYS RESTRICTED WORK ACTIVITY ONLY",
            "DAYS AWAY FROM WORK AND RESTRICTED WORK ACTIVITY",
            "MEDICAL TREATMENT",
            "NO DAYS AWAY",
            "FIRST AID",
            "PERMANENT DISABILITY",
            "FATALITY",
        ],
        p=[0.22, 0.10, 0.08, 0.20, 0.15, 0.18, 0.04, 0.03],
        size=n_rows,
    )

    incident_type = rng.choice(
        [
            "HANDLING OF MATERIALS",
            "SLIP OR FALL OF PERSON",
            "POWERED HAULAGE",
            "MACHINERY",
            "FALL OF ROOF OR BACK",
            "ELECTRICAL",
            "EXPLOSION",
            "FIRE",
            "OTHER",
        ],
        p=[0.25, 0.20, 0.15, 0.12, 0.10, 0.06, 0.04, 0.03, 0.05],
        size=n_rows,
    )

    commodity = rng.choice(
        ["COAL", "METAL", "NONMETAL", "STONE", "SAND AND GRAVEL"],
        p=[0.35, 0.20, 0.15, 0.20, 0.10],
        size=n_rows,
    )

    mine_type = rng.choice(
        ["UNDERGROUND", "SURFACE", "STRIP", "AUGER", "DREDGE"],
        p=[0.30, 0.40, 0.20, 0.05, 0.05],
        size=n_rows,
    )

    classification = rng.choice(
        [
            "MINING",
            "MAINTENANCE",
            "TRANSPORTATION",
            "PREPARATION",
            "OFFICE/CLERICAL",
        ],
        p=[0.40, 0.25, 0.20, 0.10, 0.05],
        size=n_rows,
    )

    # ── Worker experience (years) ──────────────────────────────────────────────
    # Skewed: many new workers + experienced workforce
    experience_total = np.clip(
        rng.exponential(scale=8, size=n_rows), 0, 45
    ).astype(int)
    experience_at_mine = np.clip(
        rng.exponential(scale=4, size=n_rows), 0, experience_total
    ).astype(int)

    # ── Shift info ─────────────────────────────────────────────────────────────
    shift = rng.choice(["DAY", "AFTERNOON", "NIGHT"], p=[0.50, 0.30, 0.20], size=n_rows)
    hour_of_day = rng.integers(0, 24, size=n_rows)

    # ── Other fields ───────────────────────────────────────────────────────────
    days_lost = np.where(
        np.isin(degree_of_injury, list(LTI_LABELS)),
        rng.integers(1, 200, size=n_rows),
        0,
    )

    body_part = rng.choice(
        ["BACK", "HAND", "FINGER", "KNEE", "HEAD", "EYE", "FOOT", "ARM", "SHOULDER"],
        p=[0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.07, 0.05, 0.05],
        size=n_rows,
    )

    nature_of_injury = rng.choice(
        ["STRAIN/SPRAIN", "LACERATION", "FRACTURE", "CONTUSION", "BURN", "AMPUTATION"],
        p=[0.30, 0.25, 0.20, 0.15, 0.07, 0.03],
        size=n_rows,
    )

    # ── Introduce realistic missing values (as in real MSHA exports) ───────────
    def sprinkle_nans(arr: np.ndarray, rate: float) -> np.ndarray:
        mask = rng.random(size=len(arr)) < rate
        arr = arr.astype(object)
        arr[mask] = np.nan
        return arr

    experience_at_mine = sprinkle_nans(experience_at_mine.astype(float), 0.05)
    hour_of_day        = sprinkle_nans(hour_of_day.astype(float),        0.03)
    shift              = sprinkle_nans(np.array(shift, dtype=object),    0.04)

    df = pd.DataFrame(
        {
            "ACCIDENT_DT":             accident_dates,
            "DEGREE_INJURY":           degree_of_injury,
            "INCIDENT_TYPE":           incident_type,
            "COMMODITY":               commodity,
            "MINE_TYPE":               mine_type,
            "CLASSIFICATION":          classification,
            "EXPERIENCE_TOTAL_YRS":    experience_total,
            "EXPERIENCE_AT_MINE_YRS":  experience_at_mine,
            "SHIFT":                   shift,
            "HOUR_OF_DAY":             hour_of_day,
            "DAYS_LOST":               days_lost,
            "BODY_PART":               body_part,
            "NATURE_OF_INJURY":        nature_of_injury,
        }
    )
    return df


def load_raw_data() -> pd.DataFrame:
    """Load MSHA data from disk; generate synthetic data if not found."""
    if RAW_FILE.exists():
        print(f"[INFO] Loading real MSHA data from {RAW_FILE}")
        df = pd.read_csv(RAW_FILE, low_memory=False, parse_dates=["ACCIDENT_DT"])
    else:
        print("[INFO] Real MSHA file not found → generating synthetic dataset (220K rows)...")
        df = generate_synthetic_msha()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(RAW_FILE, index=False)
        print(f"[INFO] Synthetic data saved to {RAW_FILE}")
    return df


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Create binary target: 1 = LTI / recordable, 0 = non-serious."""
    df = df.copy()
    df["TARGET"] = df["DEGREE_INJURY"].isin(LTI_LABELS).astype(int)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Core cleaning pipeline:
    - Standardise column names
    - Drop duplicates
    - Fill / drop missing values
    - Type conversions
    """
    df = df.copy()

    # Standardise text columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip().str.upper()
        df[col] = df[col].replace("NAN", np.nan)

    # Drop duplicate rows
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"[INFO] Dropped {before - len(df):,} duplicate rows.")

    # Fill numeric missings with median
    num_cols = ["EXPERIENCE_TOTAL_YRS", "EXPERIENCE_AT_MINE_YRS", "HOUR_OF_DAY"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col].fillna(df[col].median(), inplace=True)

    # Fill categorical missings with mode
    cat_cols = ["SHIFT", "INCIDENT_TYPE", "COMMODITY", "MINE_TYPE"]
    for col in cat_cols:
        if col in df.columns:
            df[col].fillna(df[col].mode()[0], inplace=True)

    # Ensure date column is datetime
    if "ACCIDENT_DT" in df.columns:
        df["ACCIDENT_DT"] = pd.to_datetime(df["ACCIDENT_DT"], errors="coerce")
        df.dropna(subset=["ACCIDENT_DT"], inplace=True)
        df.sort_values("ACCIDENT_DT", inplace=True)
        df.reset_index(drop=True, inplace=True)

    print(f"[INFO] Final clean dataset: {len(df):,} rows × {df.shape[1]} columns.")
    return df


def run_preprocessing() -> pd.DataFrame:
    """End-to-end preprocessing pipeline. Returns clean DataFrame."""
    df = load_raw_data()
    df = build_target(df)
    df = clean_data(df)
    CLEAN_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    print(f"[INFO] Clean data saved → {CLEAN_FILE}")
    return df


if __name__ == "__main__":
    run_preprocessing()
