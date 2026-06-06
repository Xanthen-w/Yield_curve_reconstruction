"""
cir_model.py — Cox-Ingersoll-Ross short-rate model.

Implements:
    • Analytical bond pricing  P(t,T) = A(τ) exp(-B(τ) r_t)
    • Continuously compounded yield curve  y(τ) = [B(τ) r_t − ln A(τ)] / τ
    • Exact MLE calibration via non-central chi-squared transition density
    • OLS calibration (Euler discretisation) as a fast fallback / initialiser
    • Monte Carlo simulation via the Milstein scheme

References
----------
Cox, J., Ingersoll, J. & Ross, S. (1985). "A Theory of the Term Structure
of Interest Rates." *Econometrica*, 53(2), 385–407.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.stats import ncx2

from config import (
    DT, MLE_BOUNDS, DE_MAXITER, DE_TOL,
    LBFGSB_MAXITER, LBFGSB_FTOL,
)


class CIRModel:
    """
    Cox-Ingersoll-Ross short-rate model.

    Attributes
    ----------
    kappa : float   Mean-reversion speed.
    theta : float   Long-run mean rate.
    sigma : float   Volatility of the short rate.
    """

    def __init__(self):
        self.kappa: float | None = None
        self.theta: float | None = None
        self.sigma: float | None = None
        self._calibrated: bool = False

    # ── BOND PRICING ─────────────────────────────────────────────────────────

    @staticmethod
    def AB(
        tau: np.ndarray,
        kappa: float,
        theta: float,
        sigma: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute CIR bond-price factors A(τ) and B(τ).

        Parameters
        ----------
        tau   : array of maturities (years).
        kappa, theta, sigma : CIR parameters.

        Returns
        -------
        A, B : arrays with the same shape as *tau*.
        """
        gamma = np.sqrt(kappa**2 + 2 * sigma**2)
        exp_gt = np.exp(gamma * tau)
        denom = (gamma + kappa) * (exp_gt - 1) + 2 * gamma

        B = 2 * (exp_gt - 1) / denom

        exponent = 2 * kappa * theta / sigma**2
        A = (2 * gamma * np.exp((kappa + gamma) * tau / 2) / denom) ** exponent
        return A, B

    def bond_price(self, rt: float, tau: np.ndarray) -> np.ndarray:
        """Zero-coupon bond price P(t, t+τ) = A(τ) exp(-B(τ) r_t)."""
        A, B = self.AB(tau, self.kappa, self.theta, self.sigma)
        return A * np.exp(-B * rt)

    def yield_curve(self, rt: float, tau: np.ndarray) -> np.ndarray:
        """Continuously compounded yield  y(τ) = [B(τ) r_t − ln A(τ)] / τ."""
        A, B = self.AB(tau, self.kappa, self.theta, self.sigma)
        return (B * rt - np.log(A)) / tau

    # ── MLE CALIBRATION ──────────────────────────────────────────────────────

    @staticmethod
    def _neg_log_likelihood(
        params: np.ndarray,
        r: np.ndarray,
        dt: float,
    ) -> float:
        """
        Negative log-likelihood via the exact non-central χ² transition density.

        The CIR process has a closed-form conditional distribution:
            r_{t+Δt} | r_t  ~  (c/2) · χ²(df, nc)
        where
            c  = 2κ / [σ²(1 − e^{-κΔt})]
            df = 2(2κθ/σ² − 1) + 2
            nc = 2 c r_t e^{-κΔt}
        """
        kappa, theta, sigma = params
        if kappa <= 0 or theta <= 0 or sigma <= 0:
            return 1e10

        c = 2 * kappa / (sigma**2 * (1 - np.exp(-kappa * dt)))
        q = 2 * kappa * theta / sigma**2 - 1
        df = 2 * q + 2
        if df <= 0:
            return 1e10

        r_prev = r[:-1]
        r_next = r[1:]
        u = c * r_prev * np.exp(-kappa * dt)
        v = c * r_next

        log_p = np.log(c) + ncx2.logpdf(2 * v, df, 2 * u)
        log_p = np.where(np.isfinite(log_p), log_p, -1e6)
        return -np.sum(log_p)

    def calibrate(
        self,
        r_series: np.ndarray,
        dt: float = DT,
        method: str = "mle",
    ) -> dict:
        """
        Calibrate CIR parameters (κ, θ, σ) from a short-rate time-series.

        Parameters
        ----------
        r_series : 1-D array of observed short-rate values.
        dt       : time-step between observations (default: 1/252).
        method   : 'mle' (exact likelihood) or 'ols' (fast Euler approximation).

        Returns
        -------
        dict with keys: kappa, theta, sigma, feller_lhs, sigma_sq,
                        feller_satisfied, neg_loglik, converged.
        """
        r = np.asarray(r_series, dtype=float)
        r = np.clip(r, 1e-5, None)

        if method == "ols":
            return self._calibrate_ols(r, dt)

        # ── Global search (differential evolution) ───────────────────────────
        bounds = MLE_BOUNDS
        ols_res = self._calibrate_ols(r, dt)
        x0 = [ols_res["kappa"], ols_res["theta"], ols_res["sigma"]]

        de_res = differential_evolution(
            self._neg_log_likelihood,
            bounds,
            args=(r, dt),
            seed=42,
            maxiter=DE_MAXITER,
            tol=DE_TOL,
            polish=True,
            workers=1,
        )

        # ── Local polish from OLS initialisation ─────────────────────────────
        lb_res = minimize(
            self._neg_log_likelihood,
            x0,
            args=(r, dt),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": LBFGSB_MAXITER, "ftol": LBFGSB_FTOL},
        )

        best = de_res if de_res.fun < lb_res.fun else lb_res
        kappa, theta, sigma = best.x

        self.kappa, self.theta, self.sigma = kappa, theta, sigma
        self._calibrated = True

        feller = 2 * kappa * theta
        return {
            "kappa": kappa,
            "theta": theta,
            "sigma": sigma,
            "feller_lhs": feller,
            "sigma_sq": sigma**2,
            "feller_satisfied": feller >= sigma**2,
            "neg_loglik": best.fun,
            "converged": best.success,
        }

    def _calibrate_ols(self, r: np.ndarray, dt: float) -> dict:
        """
        Fast OLS on the Euler-discretised SDE: Δr = (a − b r_t) Δt + ε.

        Biased for mean-reversion speed but useful as an MLE initialiser.
        """
        dr = np.diff(r)
        r_prev = r[:-1]
        X = np.column_stack([np.ones_like(r_prev), r_prev])
        coeffs, *_ = np.linalg.lstsq(X, dr / dt, rcond=None)
        a, neg_b = coeffs
        kappa = max(-neg_b, 1e-3)
        theta = max(a / kappa, 1e-4)
        residuals = dr - (kappa * (theta - r_prev)) * dt
        sigma = max(np.std(residuals) / np.sqrt(dt * np.mean(r_prev)), 1e-4)
        self.kappa, self.theta, self.sigma = kappa, theta, sigma
        self._calibrated = True
        return {"kappa": kappa, "theta": theta, "sigma": sigma}

    # ── MONTE CARLO SIMULATION ───────────────────────────────────────────────

    def simulate(
        self,
        r0: float,
        n_steps: int,
        dt: float = DT,
        n_paths: int = 1000,
        seed: int = 0,
    ) -> np.ndarray:
        """
        Simulate CIR paths via the Milstein scheme (reduces discretisation bias).

        Returns
        -------
        paths : array of shape (n_paths, n_steps + 1).
        """
        rng = np.random.default_rng(seed)
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = r0
        for t in range(n_steps):
            r = paths[:, t]
            z = rng.standard_normal(n_paths)
            sqrt_r = np.sqrt(np.maximum(r, 0))
            dr = (
                self.kappa * (self.theta - r) * dt
                + self.sigma * sqrt_r * z * np.sqrt(dt)
                + 0.25 * self.sigma**2 * (z**2 - 1) * dt
            )
            paths[:, t + 1] = np.maximum(r + dr, 0)
        return paths
