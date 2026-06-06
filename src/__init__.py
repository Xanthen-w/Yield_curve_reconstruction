"""
CIR Yield Curve Modelling — Source Package
==========================================

Implements the Cox-Ingersoll-Ross (CIR) short-rate model and its CIR++
extension for yield curve reconstruction from the 3-month rate alone.

Modules
-------
preprocessing : YieldDataPreprocessor for outlier detection and imputation.
cir_model     : Core CIR model with MLE/OLS calibration and Milstein simulation.
cir_plus_plus : CIR++ deterministic-shift extension (Brigo & Mercurio, 2001).
metrics       : Out-of-sample R², RMSE, MAE, and bias computation.
visualization : Publication-quality plotting routines.
"""

__version__ = "1.0.0"
__author__ = "Shivank Arya"
