"""
cir_plus_plus.py — CIR++ deterministic-shift extension.

Adds a maturity-dependent shift φ(τ) to the base CIR yield curve so that the
model exactly fits the average training term structure.  This eliminates the
systematic bias inherent in the single-factor CIR without adding stochastic
complexity.

Reference
---------
Brigo, D. & Mercurio, F. (2001). *Interest Rate Models — Theory and Practice*.
Springer.  Chapter 3, §3.9 (CIR++ / extended CIR).
"""

from __future__ import annotations

import numpy as np

from src.cir_model import CIRModel


class CIRPlusPlus:
    """
    CIR++ = base CIR + deterministic shift φ(τ).

    The shift is calibrated as the mean residual between model-implied and
    actual yields over the training period, independently for each maturity:

        φ(τ) = mean_t [ y_actual(τ, t) − y_CIR(τ, t) ]

    This is the MSE-optimal additive correction for a fixed base CIR.

    Attributes
    ----------
    base : CIRModel   The calibrated base model.
    phi  : np.ndarray  Shift vector, one entry per prediction maturity.
    """

    def __init__(self, base_model: CIRModel):
        self.base = base_model
        self.phi: np.ndarray | None = None

    def calibrate_shift(
        self,
        r_train_3m: np.ndarray,
        y_train_actual: np.ndarray,
        taus: np.ndarray,
    ) -> np.ndarray:
        """
        Fit the deterministic shift φ(τ).

        Parameters
        ----------
        r_train_3m     : 1-D array of 3M rates (training set).
        y_train_actual : array (n_days, n_taus) of actual yields for each τ.
        taus           : 1-D array of prediction maturities (years).

        Returns
        -------
        phi : 1-D array of shifts, shape (n_taus,).
        """
        preds = np.array(
            [self.base.yield_curve(rt, taus) for rt in r_train_3m]
        )
        self.phi = np.mean(y_train_actual - preds, axis=0)
        return self.phi

    def predict(
        self,
        r3m_series: np.ndarray,
        taus: np.ndarray,
    ) -> np.ndarray:
        """
        Predict shifted yield curve for each day.

        Parameters
        ----------
        r3m_series : 1-D array of 3M rates (test set).
        taus       : 1-D array of prediction maturities (years).

        Returns
        -------
        preds : array (n_days, n_taus).
        """
        base_preds = np.array(
            [self.base.yield_curve(rt, taus) for rt in r3m_series]
        )
        return base_preds + self.phi  # broadcast across all days
