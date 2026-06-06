"""
preprocessing.py — Yield curve data loading and cleaning.

Pipeline:
    1. Parse dates, rename columns to human-readable labels.
    2. Detect outliers via IQR-based bounds (fit on train only).
    3. Winsorise outliers → NaN.
    4. Impute: forward-fill → backward-fill → linear interpolation.
    5. Clip to enforce positivity (Feller-feasible yields).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    TRAIN_PATH, TEST_PATH, TEST_3M_PATH,
    COLUMN_MAP, IQR_MULTIPLIER,
)


# ── DATA LOADING ─────────────────────────────────────────────────────────────

def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, test (full), and test (3M-only) CSVs.

    Returns
    -------
    df_train_raw : pd.DataFrame   (index=Date, cols=3M..30Y)
    df_test_raw  : pd.DataFrame   (index=Date, cols=3M..2Y)
    df_test_3m   : pd.DataFrame   (index=Date, col=3M)
    """
    df_train = _read_and_rename(TRAIN_PATH)
    df_test  = _read_and_rename(TEST_PATH)
    df_test_3m = _read_and_rename(TEST_3M_PATH)
    return df_train, df_test, df_test_3m


def _read_and_rename(path) -> pd.DataFrame:
    """Read CSV, parse dates, rename columns."""
    df = pd.read_csv(path, skipinitialspace=True)
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index()
    # Rename coded columns → readable labels
    rename = {k: v for k, v in COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)
    return df


# ── PREPROCESSING CLASS ──────────────────────────────────────────────────────

class YieldDataPreprocessor:
    """
    Cleans yield-curve time-series with a fit/transform API.

    Fit on training data only to avoid look-ahead bias.

    Steps
    -----
    1. Outlier detection: IQR-based bounds per column.
    2. Winsorise outliers → NaN.
    3. Forward-fill → backward-fill → linear interpolation.
    4. Clip to [1e-4, ∞) for Feller-feasibility.
    """

    def __init__(self, iqr_multiplier: float = IQR_MULTIPLIER):
        self.iqr_multiplier = iqr_multiplier
        self.lower_bounds_: dict[str, float] = {}
        self.upper_bounds_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> YieldDataPreprocessor:
        """Compute per-column IQR bounds from training data."""
        for col in df.columns:
            s = df[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            self.lower_bounds_[col] = q1 - self.iqr_multiplier * iqr
            self.upper_bounds_[col] = q3 + self.iqr_multiplier * iqr
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply outlier removal, imputation, and positivity clipping."""
        df = df.copy()
        # Coerce non-numeric entries
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # Winsorise outliers → NaN
        for col in df.columns:
            if col in self.lower_bounds_:
                mask = (df[col] < self.lower_bounds_[col]) | (
                    df[col] > self.upper_bounds_[col]
                )
                df.loc[mask, col] = np.nan
        # Impute
        df = df.ffill().bfill()
        df = df.interpolate(method="linear", limit_direction="both")
        # Enforce positivity
        df = df.clip(lower=1e-4)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit on *df* and transform it."""
        return self.fit(df).transform(df)
