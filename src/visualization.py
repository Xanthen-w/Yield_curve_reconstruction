"""
visualization.py — Publication-quality plotting routines.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import r2_score

from config import (
    MATURITIES_LABEL, MATURITIES_YEARS, PRED_TAUS,
    FIGURE_DPI, FONT_SIZE, OUTPUT_DIR, SAMPLE_CURVES,
)

plt.rcParams.update({"figure.dpi": FIGURE_DPI, "font.size": FONT_SIZE})


def plot_time_series(df_train, df_test):
    fig, axes = plt.subplots(3, 3, figsize=(15, 9))
    axes = axes.flatten()
    for i, col in enumerate(MATURITIES_LABEL):
        ax = axes[i]
        if col in df_train.columns:
            ax.plot(df_train.index, df_train[col], lw=0.8, color="steelblue", label="Train")
        if col in df_test.columns:
            ax.plot(df_test.index, df_test[col], lw=0.8, color="darkorange", label="Test")
        ax.set_title(f"{col} Yield")
        ax.set_ylabel("Yield")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if i == 0:
            ax.legend(fontsize=8)
    plt.suptitle("Cleaned Yield Time-Series (Train vs Test)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "yield_timeseries.png", bbox_inches="tight")
    plt.show()


def plot_simulated_paths(paths, theta, n_show=50):
    n_steps = paths.shape[1] - 1
    t_axis = np.linspace(0, 1, n_steps + 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(t_axis, paths[:n_show].T, alpha=0.15, color="steelblue", lw=0.7)
    ax.plot(t_axis, paths.mean(axis=0), color="navy", lw=2, label="Mean path")
    ax.axhline(theta, color="red", ls="--", lw=1.5, label=f"Long-run mean θ={theta:.4f}")
    ax.set_xlabel("Years ahead")
    ax.set_ylabel("Short rate")
    ax.set_title(f"CIR Simulated Paths ({paths.shape[0]} trajectories, 1-year horizon)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "simulated_paths.png", bbox_inches="tight")
    plt.show()


def plot_yield_curves(df_test, model, actual_cols, preds_cir, n_sample=SAMPLE_CURVES):
    rng = np.random.default_rng(7)
    sample_idx = np.sort(rng.choice(len(df_test), n_sample, replace=False))
    fig, axes = plt.subplots(1, n_sample, figsize=(18, 4), sharey=False)
    for ax, idx in zip(axes, sample_idx):
        date_str = df_test.index[idx].strftime("%Y-%m-%d")
        r3m_val = df_test["3M"].iloc[idx]
        actual_vals = df_test[actual_cols].iloc[idx].values
        pred_vals = model.yield_curve(r3m_val, PRED_TAUS)
        taus_actual = MATURITIES_YEARS[1: 1 + len(actual_cols)]
        ax.plot(taus_actual, actual_vals, "o-", color="steelblue", label="Actual", lw=1.5)
        ax.plot(PRED_TAUS[:len(actual_cols)], pred_vals[:len(actual_cols)], "s--", color="darkorange", label="CIR Pred", lw=1.5)
        ax.set_title(date_str, fontsize=9)
        ax.set_xlabel("Maturity (yr)")
        ax.set_ylabel("Yield")
        ax.legend(fontsize=7)
    plt.suptitle("Base CIR: Predicted vs Actual Yield Curves (test dates)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "yield_curves_comparison.png", bbox_inches="tight")
    plt.show()


def plot_r2_bars(actuals, preds, col_names, title="Base CIR"):
    fig, ax = plt.subplots(figsize=(10, 4))
    r2_vals = [r2_score(actuals[:, i], preds[:, i]) for i in range(actuals.shape[1])]
    colors = ["green" if v > 0.85 else "darkorange" if v > 0.5 else "red" for v in r2_vals]
    ax.bar(col_names, r2_vals, color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(0.85, ls="--", color="navy", lw=1.5, label="Target R² = 0.85")
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("Out-of-sample R²")
    ax.set_title(f"{title}: R² by Maturity")
    ax.legend()
    for i, v in enumerate(r2_vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"r2_bar_{title.lower().replace(' ', '_')}.png", bbox_inches="tight")
    plt.show()


def plot_comparison(actuals, preds_cir, preds_cirpp, col_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, preds, title in zip(axes, [preds_cir, preds_cirpp], ["Base CIR", "CIR++"]):
        n = min(actuals.shape[1], preds.shape[1])
        r2_by_mat = [r2_score(actuals[:, i], preds[:, i]) for i in range(n)]
        names = col_names[:n]
        colors = ["green" if v > 0.85 else "darkorange" if v > 0.5 else "red" for v in r2_by_mat]
        ax.bar(names, r2_by_mat, color=colors, edgecolor="black", alpha=0.85)
        ax.axhline(0.85, ls="--", color="navy", lw=1.5, label="Target R²=0.85")
        ax.set_ylim(-0.1, 1.05)
        ax.set_title(f"{title}: R² by Maturity")
        ax.set_ylabel("R²")
        ax.legend(fontsize=8)
        for i, v in enumerate(r2_by_mat):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    plt.suptitle("Base CIR vs CIR++: Out-of-Sample R² Comparison", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "cir_vs_cirpp_comparison.png", bbox_inches="tight")
    plt.show()


def plot_residuals(actuals, preds_cir, preds_cirpp, col_names):
    n = min(actuals.shape[1], preds_cir.shape[1], preds_cirpp.shape[1])
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = np.atleast_2d(axes).flatten()
    for i in range(n):
        ax = axes[i]
        res_base = actuals[:, i] - preds_cir[:, i]
        res_pp = actuals[:, i] - preds_cirpp[:, i]
        ax.hist(res_base, bins=30, alpha=0.5, color="steelblue", label="Base CIR")
        ax.hist(res_pp, bins=30, alpha=0.5, color="darkorange", label="CIR++")
        ax.axvline(0, color="black", lw=1)
        ax.set_title(f"{col_names[i]} Residuals")
        ax.set_xlabel("Actual - Predicted")
        if i == 0:
            ax.legend(fontsize=8)
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Residual Distributions by Maturity", fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "residuals.png", bbox_inches="tight")
    plt.show()
