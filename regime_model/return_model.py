"""Predictive model 2: next-quarter excess returns of stocks, 10-year Treasuries and Baa credit (Chloe, 4 Dec 2026).

Spec fixed and committed before any fit was scored. Same inputs and setup as the fall model (fall_model.py).

Targets at month end d (3-month sums of monthly excess returns over months d+1..d+3; regime_money_test.returns):
    y_eq = Mkt-RF,   y_tsy = 10-year Treasury minus T-bill,   y_crd = Baa minus duration-matched Treasury
    Known only at d + 3 months; a refit at r trains on rows d <= r - 3 months (overlapping rows).
Features: fall_model.FEATURES (spread, dspread, curve, trend, mom12, vol6), standardised with the training mean/sd.
Model, per asset (conjugate Bayesian linear regression, heavy shrinkage because return predictability is small):
    y = a + z b + e,   e ~ N(0, s^2),  s^2 = training residual variance of the intercept-only model
    a ~ N(0, 100 s^2)  (diffuse),   b_j ~ N(0, (0.1 s)^2)   each feature can a priori move the forecast by about
    a tenth of a standard deviation of y per standard deviation of the feature (fixed, not tuned)
    posterior mean = (Z'Z / s^2 + B0^-1)^-1 Z'y / s^2;   forecast = posterior-mean prediction
Refit every January on rows since 1962-07; first forecast 1973-01. Benchmarks: the expanding historical mean
(Campbell and Thompson 2008) and the same regression with trend only.

Scores (development 1973-2014; forecasts for d, outcomes to 2015-03):
    out-of-sample R^2 = 1 - sum (y - f_model)^2 / sum (y - f_mean)^2
    Clark-West (2007) test for nested models: adj_t = (y - f_mean)^2 - [(y - f_model)^2 - (f_mean - f_model)^2],
    one-sided t-test on mean(adj) with Newey-West (5 lags, overlapping 3-month targets)
Strategy (monthly rebalancing, stocks vs Treasuries, 10bp per unit traded):
    w_eq = clip(0.6 + 10 * Delta, 0.3, 0.9),  Delta = model forecast of (y_eq - y_tsy) minus the historical-mean
    forecast of the same;  compared with static 60/40 and the trend rule (30% stocks when trend < 0).
Pre-registered pass rule on development 1973-2014:
    (1) equity OOS R^2 > 0 with Clark-West p < 0.05, and (2) strategy Sharpe at least that of static 60/40
    and of the trend rule.
2015-2024 is held back, as for the fall model.
"""
from __future__ import annotations

import numpy as np

PRIOR_SLOPE_SD = 0.1        # in units of sd(y) per sd(feature)
PRIOR_INTERCEPT_VAR = 100.0
TILT = 10.0
W_MIN, W_MAX, W_BASE = 0.3, 0.9, 0.6


def fit(X: np.ndarray, y: np.ndarray):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    s2 = float(np.var(y))
    B0inv = np.diag(np.r_[1 / (PRIOR_INTERCEPT_VAR * s2), np.full(X.shape[1], 1 / (PRIOR_SLOPE_SD ** 2 * s2))])
    b = np.linalg.solve(Z.T @ Z / s2 + B0inv, Z.T @ y / s2)
    return mu, sd, b


def predict(model, x: np.ndarray) -> float:
    mu, sd, b = model
    return float(np.r_[1.0, (x - mu) / sd] @ b)


def weight(delta: np.ndarray) -> np.ndarray:
    return np.clip(W_BASE + TILT * delta, W_MIN, W_MAX)
