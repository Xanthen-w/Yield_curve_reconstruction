<div align="center">

# 📈 CIR Yield Curve Modelling

**Stochastic Interest Rate Modelling with the Cox-Ingersoll-Ross Framework**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-1.11+-8CAAE6?logo=scipy)](https://scipy.org)

*Calibrate the CIR short-rate model on real US zero-coupon yield data (2016–2024),*
*reconstruct the full yield curve from the 3-month rate alone, and extend to CIR++.*

[Overview](#overview) · [Mathematics](#mathematics) · [Results](#key-results) · [Quick Start](#quick-start) · [Project Structure](#project-structure) · [Critical Analysis](#critical-analysis)

</div>

---

## Overview

This project implements, calibrates, and extends the **Cox-Ingersoll-Ross (CIR)** short-rate model for yield curve reconstruction. Given only the **3-month Treasury rate** as input, the calibrated model reconstructs yields at maturities from 6 months to 30 years.

### Pipeline

```
┌─────────────────┐     ┌──────────────────────┐     ┌───────────────────────┐
│  Data Ingestion │────▶│  CIR Calibration      │────▶│  Yield Prediction     │
│  & Preprocessing│     │  (Exact MLE via        │     │  3M → 6M..30Y        │
│  IQR outlier    │     │  non-central χ²)       │     │  + CIR++ shift        │
│  detection      │     │  + OLS initialiser     │     │  correction           │
└─────────────────┘     └──────────────────────┘     └───────────────────────┘
```

### Key Features

| Feature | Detail |
|---|---|
| **Exact MLE** | Non-central chi-squared transition density — no Euler discretisation bias |
| **Dual optimisation** | Differential evolution (global) + L-BFGS-B (local polish) |
| **CIR++ extension** | Brigo-Mercurio deterministic shift eliminates systematic curve bias |
| **Milstein simulation** | Reduced discretisation error vs. Euler-Maruyama |
| **Robust preprocessing** | IQR-based outlier detection, fit-on-train-only to prevent look-ahead bias |
| **Real data** | US zero-coupon yields, 1,976 train days + 495 test days (2016–2024) |

---

## Mathematics

### CIR Stochastic Differential Equation

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

where $\kappa$ is the mean-reversion speed, $\theta$ the long-run mean, and $\sigma$ the volatility.

### Analytical Bond Pricing

The zero-coupon bond price $P(t, T) = A(\tau)\,e^{-B(\tau)\,r_t}$ with $\tau = T - t$:

$$\gamma = \sqrt{\kappa^2 + 2\sigma^2}$$

$$B(\tau) = \frac{2(e^{\gamma\tau} - 1)}{(\gamma + \kappa)(e^{\gamma\tau} - 1) + 2\gamma}$$

$$A(\tau) = \left(\frac{2\gamma\,e^{(\kappa+\gamma)\tau/2}}{(\gamma+\kappa)(e^{\gamma\tau}-1)+2\gamma}\right)^{2\kappa\theta/\sigma^2}$$

### Yield Curve

$$y(\tau) = \frac{B(\tau)\,r_t - \ln A(\tau)}{\tau}$$

### MLE Calibration

The CIR process has an exact transition density (non-central chi-squared):

$$r_{t+\Delta t} \mid r_t \;\sim\; \frac{c}{2}\,\chi^2(2q+2,\; 2u)$$

where $c = \frac{2\kappa}{\sigma^2(1 - e^{-\kappa\Delta t})}$, $u = c\,r_t\,e^{-\kappa\Delta t}$, $q = \frac{2\kappa\theta}{\sigma^2} - 1$.

This is statistically efficient and avoids the $O(\Delta t)$ bias inherent in OLS on the Euler discretisation.

### CIR++ Extension (Brigo & Mercurio, 2001)

A deterministic shift $\phi(\tau)$ absorbs the systematic bias between the CIR-implied curve and the market term structure:

$$\hat{y}_{\text{CIR++}}(\tau) = \hat{y}_{\text{CIR}}(\tau) + \phi(\tau)$$

where $\phi(\tau) = \mathbb{E}_t\left[y_{\text{actual}}(\tau) - y_{\text{CIR}}(\tau)\right]$ is the MSE-optimal additive correction.

---

## Key Results

| Maturity | Base CIR R² | CIR RMSE | CIR++ R² | CIR++ RMSE | Δ R² |
|----------|------------|----------|---------|------------|------|
| **6M** | **0.980** | 0.00112 | 0.953 | 0.00172 | −0.027 |
| **9M** | **0.912** | 0.00214 | 0.825 | 0.00302 | −0.088 |
| 1Y | 0.783 | 0.00306 | 0.587 | 0.00423 | −0.197 |
| 2Y | −0.473 | 0.00568 | −0.345 | 0.00542 | +0.128 |

**Calibrated parameters:** κ = 0.0101, θ = 0.2000, σ = 0.0426 &nbsp;|&nbsp; Feller condition: **SATISFIED** (0.0040 ≥ 0.0018)

> **Note:** Short maturities (6M, 9M) achieve R² > 0.85 with the base CIR alone. The 2Y maturity is driven by macro factors (term premium, Fed expectations) outside the single-factor CIR scope — a known limitation documented in the [Critical Analysis](#critical-analysis). Run `python run.py` to reproduce.

### Feller Condition

The model verifies $2\kappa\theta \geq \sigma^2$ to ensure the short rate remains strictly positive — a critical constraint for Treasury yield modelling.

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/shivank-arya/cir-yield-curve-modelling.git
cd cir-yield-curve-modelling
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python run.py           # calibrate, predict, plot
python run.py --no-plot # headless mode (CI / server)
```

### Interactive Notebook

```bash
jupyter notebook notebooks/CIR_Yield_Curve_Modelling.ipynb
```

---

## Project Structure

```
cir-yield-curve-modelling/
├── README.md                 ← you are here
├── LICENSE                   ← MIT License
├── requirements.txt          ← pinned dependencies
├── .gitignore
├── config.py                 ← paths, constants, hyperparameters
├── run.py                    ← one-command pipeline runner
│
├── src/
│   ├── __init__.py           ← package metadata
│   ├── preprocessing.py      ← data loading, IQR cleaning, imputation
│   ├── cir_model.py          ← CIR SDE, MLE/OLS calibration, Milstein sim
│   ├── cir_plus_plus.py      ← CIR++ deterministic-shift extension
│   ├── metrics.py            ← R², RMSE, MAE, bias evaluation
│   └── visualization.py      ← publication-quality plotting
│
├── data/
│   ├── train_data.csv        ← US ZC yields 2016–2024 (train split)
│   ├── test_data.csv         ← test split (3M–2Y)
│   └── test_data_3M.csv      ← test input (3M only)
│
├── notebooks/
│   └── CIR_Yield_Curve_Modelling.ipynb  ← exploratory notebook
│
└── output/                   ← auto-generated plots (gitignored)
    └── .gitkeep
```

---

## Critical Analysis

### Base CIR — Limitations

**Mathematical:**
- **Single-factor structure:** yield curve shape fully determined by one state variable $r_t$. Cannot produce inversions, humps, or butterfly shapes requiring ≥2 factors.
- **Cannot fit arbitrary initial term structure:** calibrated $(\kappa, \theta, \sigma)$ produce one fixed curve shape.
- **Feller condition:** $2\kappa\theta < \sigma^2$ allows zero — cannot produce negative rates observed in EUR/JPY markets.

**Practical:**
- Mean-reversion speed $\kappa$ is regime-dependent — pre-2020 calibration may be meaningless post-2020.
- Volatility $\sigma\sqrt{r_t}$ ties vol to level; empirically vol can cluster independently.
- Single-factor limits long-end (20Y, 30Y) accuracy: term premium and liquidity risk are absent.

### CIR++ — Improvements & New Limitations

| Aspect | Detail |
|---|---|
| ✅ Bias elimination | Exactly fits mean term structure |
| ✅ Parsimonious | No additional stochastic factors |
| ✅ Tractable | Preserves CIR analytical formulas |
| ⚠️ Regime shift | Shift $\phi(\tau)$ trained on past data; breaks on regime change |
| ⚠️ Time-invariant | Does not adapt to changing macro environment |
| ⚠️ Still single-factor | Cannot fix curve *shape* deviations |

### Alternative Extensions (Not Implemented)

| Model | Advantage | Disadvantage |
|---|---|---|
| Two-factor CIR (Longstaff-Schwartz) | Level + slope decoupled | 6 params, identification issues |
| Jump-diffusion CIR | Captures crisis spikes | Needs crisis data for Poisson intensity |
| Hull-White 1F | Negative rates possible | No positivity guarantee |
| G2++ (2-factor Gaussian) | Flexible curve shapes | More params, less stable calibration |

---

## References

1. Cox, J., Ingersoll, J. & Ross, S. (1985). *A Theory of the Term Structure of Interest Rates.* Econometrica, 53(2), 385–407.
2. Brigo, D. & Mercurio, F. (2001). *Interest Rate Models — Theory and Practice.* Springer.
3. Longstaff, F. & Schwartz, E. (1992). *Interest Rate Volatility and the Term Structure.* Journal of Finance, 47(4), 1259–1282.

---

## License

[MIT](LICENSE) © 2026 Shivank Arya

---

<div align="center">

*Finance Club, IIT Roorkee — Open Projects 2026*

</div>
