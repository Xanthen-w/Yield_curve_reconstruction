"""
config.py — Global constants and path configuration.
"""

from pathlib import Path
import numpy as np

# ── PATHS ────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent
DATA_DIR   = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "output"

TRAIN_PATH    = DATA_DIR / "train_data.csv"
TEST_PATH     = DATA_DIR / "test_data.csv"
TEST_3M_PATH  = DATA_DIR / "test_data_3M.csv"

# ── YIELD CURVE SPECIFICATION ────────────────────────────────────────────────
# Column names in raw CSVs  →  human-readable maturity labels
COLUMN_MAP = {
    "ZC025YR": "3M",
    "ZC050YR": "6M",
    "ZC075YR": "9M",
    "ZC100YR": "1Y",
    "ZC200YR": "2Y",
    "ZC500YR": "5Y",
    "ZC1000YR": "10Y",
    "ZC2000YR": "20Y",
    "ZC3000YR": "30Y",
}

MATURITIES_LABEL = ["3M", "6M", "9M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"]
MATURITIES_YEARS = np.array([0.25, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])

# Prediction targets: everything except 3M (which is the input)
PRED_IDX  = list(range(1, 9))          # indices 1..8
PRED_TAUS = MATURITIES_YEARS[PRED_IDX]
PRED_COLS = [MATURITIES_LABEL[i] for i in PRED_IDX]

# ── PREPROCESSING ────────────────────────────────────────────────────────────
IQR_MULTIPLIER = 3.0

# ── CALIBRATION ──────────────────────────────────────────────────────────────
DT = 1 / 252          # daily time-step (business days)
MLE_BOUNDS = [
    (1e-3, 5.0),      # κ  (mean-reversion speed)
    (1e-4, 0.20),     # θ  (long-run mean)
    (1e-4, 0.50),     # σ  (volatility)
]
DE_MAXITER = 300
DE_TOL     = 1e-8
LBFGSB_MAXITER = 2000
LBFGSB_FTOL    = 1e-12

# ── SIMULATION ───────────────────────────────────────────────────────────────
SIM_N_PATHS  = 200
SIM_N_STEPS  = 252    # 1-year horizon
SIM_SEED     = 1

# ── PLOTTING ─────────────────────────────────────────────────────────────────
FIGURE_DPI    = 150
FONT_SIZE     = 11
SAMPLE_CURVES = 5     # number of test dates to plot
