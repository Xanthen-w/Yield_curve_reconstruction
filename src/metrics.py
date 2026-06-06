"""
metrics.py — Out-of-sample evaluation utilities.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error


def compute_metrics(actuals, preds, col_names):
    rows = []
    for i, name in enumerate(col_names):
        a, p = actuals[:, i], preds[:, i]
        rows.append({
            "Maturity": name,
            "R²": r2_score(a, p),
            "RMSE": np.sqrt(mean_squared_error(a, p)),
            "MAE": np.mean(np.abs(a - p)),
            "Bias": np.mean(p - a),
        })
    return pd.DataFrame(rows).set_index("Maturity")


def overall_r2(actuals, preds):
    return r2_score(actuals.ravel(), preds.ravel())


def summary_table(actuals, preds_cir, preds_cirpp, col_names):
    rows = []
    for i, col in enumerate(col_names):
        r2_b = r2_score(actuals[:, i], preds_cir[:, i])
        r2_pp = r2_score(actuals[:, i], preds_cirpp[:, i])
        rmse_b = np.sqrt(mean_squared_error(actuals[:, i], preds_cir[:, i]))
        rmse_pp = np.sqrt(mean_squared_error(actuals[:, i], preds_cirpp[:, i]))
        rows.append({
            "Maturity": col,
            "CIR R²": r2_b, "CIR RMSE": rmse_b,
            "CIR++ R²": r2_pp, "CIR++ RMSE": rmse_pp,
            "ΔR²": r2_pp - r2_b,
        })
    return pd.DataFrame(rows).set_index("Maturity")
