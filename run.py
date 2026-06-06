#!/usr/bin/env python3
"""
run.py — End-to-end CIR yield-curve modelling pipeline.

Usage:
    python run.py              # full pipeline with plots
    python run.py --no-plot    # skip visualisation (CI / headless)
"""

import sys
import argparse
import numpy as np
import pandas as pd

# Ensure project root is on sys.path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    PRED_TAUS, PRED_COLS, MATURITIES_YEARS, DT, OUTPUT_DIR,
    SIM_N_PATHS, SIM_N_STEPS, SIM_SEED,
)
from src.preprocessing import load_raw_data, YieldDataPreprocessor
from src.cir_model import CIRModel
from src.cir_plus_plus import CIRPlusPlus
from src.metrics import compute_metrics, overall_r2, summary_table


def main(plot: bool = True):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. DATA LOADING & PREPROCESSING ──────────────────────────────────
    print("=" * 70)
    print("STAGE 1 — Data Loading & Preprocessing")
    print("=" * 70)

    df_train_raw, df_test_raw, df_test_3m_raw = load_raw_data()
    print(f"  Train shape : {df_train_raw.shape}")
    print(f"  Test shape  : {df_test_raw.shape}")
    print(f"  Test 3M     : {df_test_3m_raw.shape}")

    preprocessor = YieldDataPreprocessor()
    df_train = preprocessor.fit_transform(df_train_raw)
    df_test = preprocessor.transform(df_test_raw)
    df_test_3m = preprocessor.transform(df_test_3m_raw)

    print(f"  Missing after cleaning — train: {df_train.isna().sum().sum()}")
    print(f"  Missing after cleaning — test:  {df_test.isna().sum().sum()}")
    print()

    # ── 2. BASE CIR CALIBRATION ─────────────────────────────────────────
    print("=" * 70)
    print("STAGE 2 — CIR Model Calibration (MLE)")
    print("=" * 70)

    r_train = df_train["3M"].values
    cir = CIRModel()
    cal = cir.calibrate(r_train, dt=DT, method="mle")

    for k, v in cal.items():
        print(f"  {k:>25s}: {v}")

    feller_status = "SATISFIED" if cal["feller_satisfied"] else "VIOLATED"
    print(f"\n  Feller condition 2κθ ≥ σ²: "
          f"{cal['feller_lhs']:.6f} ≥ {cal['sigma_sq']:.6f}  →  {feller_status}")
    if not cal["feller_satisfied"]:
        print("  [WARNING] Feller violated — zero boundary reachable.")
    print()

    # OLS comparison
    cir_ols = CIRModel()
    ols = cir_ols.calibrate(r_train, method="ols")
    comparison = pd.DataFrame({
        "OLS": [ols["kappa"], ols["theta"], ols["sigma"]],
        "MLE": [cal["kappa"], cal["theta"], cal["sigma"]],
    }, index=["κ", "θ", "σ"])
    print("  Calibration method comparison:")
    for line in comparison.round(6).to_string().splitlines():
        print(f"    {line}")
    print()

    # ── 3. YIELD CURVE PREDICTION ────────────────────────────────────────
    print("=" * 70)
    print("STAGE 3 — Yield Curve Prediction (3M → full curve)")
    print("=" * 70)

    # Determine which prediction columns actually exist in test data
    available_cols = [c for c in PRED_COLS if c in df_test.columns]
    available_idx = [PRED_COLS.index(c) for c in available_cols]
    available_taus = PRED_TAUS[available_idx]

    r_test_3m = df_test["3M"].values
    actuals = df_test[available_cols].values

    preds_cir_full = np.array([cir.yield_curve(rt, PRED_TAUS) for rt in r_test_3m])
    preds_cir = preds_cir_full[:, available_idx]

    print("\n  Base CIR — Per-maturity metrics:")
    metrics_cir = compute_metrics(actuals, preds_cir, available_cols)
    for line in metrics_cir.round(5).to_string().splitlines():
        print(f"    {line}")
    ov_cir = overall_r2(actuals, preds_cir)
    target_met = "PASS ✓" if ov_cir > 0.85 else "FAIL"
    print(f"\n  Overall R²: {ov_cir:.4f}  ({target_met})")
    print()

    # ── 4. CIR++ EXTENSION ──────────────────────────────────────────────
    print("=" * 70)
    print("STAGE 4 — CIR++ Deterministic-Shift Extension")
    print("=" * 70)

    # Calibrate shift on training data (use only available columns)
    train_actual_cols = [c for c in available_cols if c in df_train.columns]
    train_col_idx = [available_cols.index(c) for c in train_actual_cols]
    train_taus = available_taus[train_col_idx]
    y_train_actual = df_train[train_actual_cols].values

    cir_pp = CIRPlusPlus(cir)
    shifts = cir_pp.calibrate_shift(r_train, y_train_actual, train_taus)

    shift_df = pd.Series(shifts, index=train_actual_cols, name="φ(τ)")
    print("  Deterministic shifts φ(τ):")
    for line in shift_df.round(6).to_string().splitlines():
        print(f"    {line}")
    print("  (Positive → CIR underestimated; Negative → overestimated)")
    print()

    preds_cirpp_full = cir_pp.predict(r_test_3m, train_taus)
    # Align to available test columns
    test_align_idx = [train_actual_cols.index(c) for c in train_actual_cols if c in available_cols]
    actuals_aligned = df_test[train_actual_cols].values
    preds_cirpp = preds_cirpp_full[:, test_align_idx]
    preds_cir_aligned = np.array([cir.yield_curve(rt, train_taus) for rt in r_test_3m])[:, test_align_idx]

    print("  CIR++ — Per-maturity metrics:")
    metrics_pp = compute_metrics(actuals_aligned, preds_cirpp, train_actual_cols)
    for line in metrics_pp.round(5).to_string().splitlines():
        print(f"    {line}")
    ov_pp = overall_r2(actuals_aligned, preds_cirpp)
    target_met_pp = "PASS ✓" if ov_pp > 0.85 else "FAIL"
    print(f"\n  Overall R²: {ov_pp:.4f}  ({target_met_pp})")
    print()

    # ── 5. FINAL SUMMARY ────────────────────────────────────────────────
    print("=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    summary = summary_table(actuals_aligned, preds_cir_aligned, preds_cirpp, train_actual_cols)
    for line in summary.round(5).to_string().splitlines():
        print(f"  {line}")
    print()
    print(f"  Overall R²  —  Base CIR: {overall_r2(actuals_aligned, preds_cir_aligned):.4f}  |  CIR++: {ov_pp:.4f}")
    print(f"  Parameters  :  κ={cir.kappa:.4f}  θ={cir.theta:.4f}  σ={cir.sigma:.4f}")
    print(f"  Feller (2κθ ≥ σ²): {2*cir.kappa*cir.theta:.4f} ≥ {cir.sigma**2:.4f}")
    print()

    # ── 6. VISUALISATION ─────────────────────────────────────────────────
    if plot:
        print("Generating plots → output/")
        from src.visualization import (
            plot_time_series, plot_simulated_paths,
            plot_r2_bars, plot_comparison, plot_residuals,
        )
        plot_time_series(df_train, df_test)

        paths = cir.simulate(r_train[-1], SIM_N_STEPS, n_paths=SIM_N_PATHS, seed=SIM_SEED)
        plot_simulated_paths(paths, cir.theta)

        plot_r2_bars(actuals_aligned, preds_cir_aligned, train_actual_cols, title="Base CIR")
        plot_comparison(actuals_aligned, preds_cir_aligned, preds_cirpp, train_actual_cols)
        plot_residuals(actuals_aligned, preds_cir_aligned, preds_cirpp, train_actual_cols)

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIR Yield Curve Modelling Pipeline")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation")
    args = parser.parse_args()
    main(plot=not args.no_plot)
