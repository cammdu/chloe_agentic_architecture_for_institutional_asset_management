"""Direct Bayesian phase forecaster: P(phase at decision month + h | evidence known on the decision date).

Why this replaced the Markov-switching emission model as the cycle layer (development window only,
holdout sealed): the generative model (cycle_model.py) scored 1.40 at h = 1 on 1980-2014 vs 1.39 for
climatology. A direct map from the same evidence to the phase h months ahead scored 1.11 vs 1.47 for
climatology on 1986-2014 (quarterly origins, ridge fit). See data/regime_model/eval_cycle_dev.csv.

Features z_t (month t, as known on the decision date; standardised with the training mean and sd):
    f_t        latent activity factor (cycle_factor.py, Chauvet-style one-factor DFM)
    f3_t       = mean(f_{t-2..t})            f12_t = mean(f_{t-11..t})
    gap_u_t    = UNRATE_t - NROU_t           dgap_u_t = gap_u_t - gap_u_{t-3}    du12_t = gap_u_t - gap_u_{t-12}
    curve_t    = GS10_t - TB3MS_t            spread_t = BAA_t - GS10_t           nfci_t (first prints)
    x_t = [1, z_t]   (P = 10 columns)

Lead. On a decision date d the last month with all features is t_last < month(d); the forecast for
month(d) + h uses the model fitted at lead L = h + gap, gap = months from t_last to month(d).
One model per lead L in 0..MAX_LEAD.

Likelihood (multinomial logit, reference class K = Recession has beta_K = 0):
    P(y = k | x) = exp(x beta_k) / sum_j exp(x beta_j)
Prior: beta_k ~ N(0, diag(100, 0.3, ..., 0.3))  (diffuse intercept; slopes shrunk, variance 0.3 fixed
before any evaluation and never tuned).

Gibbs by Polya-Gamma augmentation (Polson, Scott and Windle 2013, Section 3.3), class by class:
    C_ik     = log sum_{j != k} exp(x_i beta_j)
    eta_ik   = x_i beta_k - C_ik
    omega_ik ~ PG(1, eta_ik)
    kappa_ik = 1{y_i = k} - 1/2
    V_k      = (X' Omega_k X + B0^-1)^-1
    m_k      = V_k X' (kappa_k + Omega_k C_k)
    beta_k   ~ N(m_k, V_k)
Prediction averages over the M kept draws:  P(k | x) = (1/M) sum_m softmax(x B_m)_k, floored at 0.002
and renormalised.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .answer_keys import PHASES
from .polya_gamma import pg1

FEATURES = ("f", "f3", "f12", "gap_u", "dgap_u", "du12", "curve", "spread", "nfci")
# Market-priced inputs (yield curve, Baa spread, NFCI). Dropped in the macro-only variant (Chloe, 17 Dec 2026)
# so that regime probabilities used to study market signals are not built from those same market prices.
MARKET_FEATURES = ("curve", "spread", "nfci")
MACRO_FEATURES = tuple(f for f in FEATURES if f not in MARKET_FEATURES)
PRIOR_VAR_SLOPE = 0.3
PRIOR_VAR_INTERCEPT = 100.0
MAX_LEAD = 6
FLOOR = 0.002
TRAIN_START = pd.Timestamp("1970-01-31")


def feature_frame(e: pd.DataFrame, drivers: pd.DataFrame, features: Sequence[str] = FEATURES) -> pd.DataFrame:
    """Monthly feature table (unstandardised). Rows only where every requested feature exists.
    features = MACRO_FEATURES gives the macro-only variant (no market inputs)."""
    X = pd.concat([e[["f", "gap_u", "dgap_u"]], drivers[["curve", "spread", "nfci"]]], axis=1, sort=True)
    X[["curve", "spread", "nfci"]] = X[["curve", "spread", "nfci"]].ffill()
    X["f3"] = X["f"].rolling(3).mean()
    X["f12"] = X["f"].rolling(12).mean()
    X["du12"] = X["gap_u"] - X["gap_u"].shift(12)
    return X[list(features)].dropna()


def fit_mlogit(X: np.ndarray, y: np.ndarray, K: int, seed: int, n_iter: int = 2000, burn: int = 500,
               thin: int = 5) -> np.ndarray:
    """PG Gibbs for the multinomial logit. X: (n, P) with intercept column first. Returns (draws, P, K)."""
    rng = np.random.default_rng(seed)
    n, P = X.shape
    B0inv = np.diag(1.0 / np.r_[PRIOR_VAR_INTERCEPT, np.full(P - 1, PRIOR_VAR_SLOPE)])
    B = np.zeros((P, K))
    Y = np.eye(K)[y]
    keep = []
    for it in range(n_iter):
        for k in range(K - 1):                                   # class K-1 is the reference (beta = 0)
            Z = X @ B
            C = logsumexp(np.delete(Z, k, axis=1), axis=1)      # C_ik
            eta = Z[:, k] - C
            om = pg1(eta, rng)                                  # omega_ik ~ PG(1, eta_ik)
            kappa = Y[:, k] - 0.5
            prec = X.T @ (X * om[:, None]) + B0inv
            L = np.linalg.cholesky(prec)
            rhs = X.T @ (kappa + om * C)
            mean = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
            B[:, k] = mean + np.linalg.solve(L.T, rng.standard_normal(P))
        if it >= burn and (it - burn) % thin == 0:
            keep.append(B.copy())
    return np.asarray(keep)


@dataclass
class DirectParams:
    mean: np.ndarray                                   # (P-1,) training feature means
    sd: np.ndarray                                     # (P-1,)
    draws: Dict[int, np.ndarray] = field(default_factory=dict)   # lead L -> (M, P, K)
    features: Tuple[str, ...] = FEATURES                          # columns the model was fitted on

    def design(self, X: pd.DataFrame) -> np.ndarray:
        cols = list(getattr(self, "features", FEATURES))         # params pickled before 17 Dec 2026 lack it
        z = (X[cols].to_numpy(float) - self.mean) / self.sd
        return np.c_[np.ones(len(z)), z]

    def predict(self, x_row: np.ndarray, lead: int) -> np.ndarray:
        """P(phase) for one design row: mean over draws of softmax(x B_m), floored."""
        L = min(max(lead, 0), max(self.draws))
        Z = np.einsum("p,mpk->mk", x_row, self.draws[L])
        p = np.exp(Z - logsumexp(Z, axis=1, keepdims=True)).mean(0)
        p = np.maximum(p, FLOOR)
        return p / p.sum()


def fit_direct(X: pd.DataFrame, phase: pd.Series, seed: int = 20261202, leads: Sequence[int] = range(MAX_LEAD + 1),
               n_iter: int = 2000, burn: int = 500, thin: int = 5) -> DirectParams:
    """Fit one multinomial logit per lead L on pairs (features at t, phase at t + L).
    phase must already be cut to labels known at the refit date (answer_keys.LABEL_LAG_MONTHS)."""
    X = X[X.index >= TRAIN_START]
    y_all = phase.map(PHASES.index)
    base = X.loc[X.index.isin(y_all.index)]
    p = DirectParams(mean=base.to_numpy(float).mean(0), sd=base.to_numpy(float).std(0, ddof=1),
                     features=tuple(X.columns))
    for L in leads:
        target = (X.index + pd.offsets.MonthEnd(L)) if L else X.index
        y = y_all.reindex(target)
        ok = y.notna().to_numpy()
        D = p.design(X.loc[ok])
        p.draws[L] = fit_mlogit(D, y.to_numpy()[ok].astype(int), len(PHASES), seed + L, n_iter, burn, thin)
    return p


def forecast(X: pd.DataFrame, params: DirectParams, decision_month: pd.Timestamp,
             horizons=(0, 1, 3)) -> Dict[int, np.ndarray]:
    """{h: P(phase at decision_month + h)} from the last month with complete features."""
    last = X.index[-1]
    gap = (decision_month.year - last.year) * 12 + (decision_month.month - last.month)
    x = params.design(X.iloc[[-1]])[0]
    return {h: params.predict(x, gap + h) for h in horizons}


# =============================================================================
# Ensemble with calibrated persistence (Chloe, 2 Dec 2026; kept after the 1980-2014 test:
# weighted log loss 1.171 vs 1.306 direct and 1.310 persistence, DM p = 0.04 and 0.008; confirmed with
# real-time labels on 1992-2014: 1.247 vs 1.395 direct, 1.628 persistence, 1.576 climatology)
# =============================================================================
#     persistence  j = the latest month of the real-time cycle key at d (realtime_key.py), no delay
#                  g = months from that month to the target month d + h
#                  p_pers(k | j) = (n_jk + 1) / (n_j + 4),  n_jk = pairs (s, s + g) in the real-time key
#                  with s + g <= d - 24 months (settled labels only)
#     ensemble     p = 0.5 p_direct + 0.5 p_pers          (linear opinion pool, fixed weights)
ENSEMBLE_WEIGHT = 0.5


def persistence(realtime_phase: pd.Series, decision_date: pd.Timestamp, h: int, lag_months: int) -> np.ndarray:
    """Calibrated persistence forecast for month(decision_date) + h from the real-time key as of that date."""
    K = len(PHASES)
    d = pd.Timestamp(decision_date)
    y = realtime_phase.map(PHASES.index)
    last = y.index[-1]
    tgt = d + pd.offsets.MonthEnd(h) if h else d + pd.offsets.MonthEnd(0)
    g = max(1, (tgt.year - last.year) * 12 + (tgt.month - last.month))
    settled = y[y.index <= d - pd.DateOffset(months=lag_months)].to_numpy()
    a, b = settled[:-g], settled[g:]
    N = np.ones((K, K)) + np.array([[np.sum((a == i) & (b == j)) for j in range(K)] for i in range(K)])
    return N[y.iloc[-1]] / N[y.iloc[-1]].sum()


def ensemble(p_direct: Dict[int, np.ndarray], realtime_phase: pd.Series, decision_date: pd.Timestamp,
             lag_months: int) -> Dict[int, np.ndarray]:
    return {h: ENSEMBLE_WEIGHT * p + (1 - ENSEMBLE_WEIGHT) * persistence(realtime_phase, decision_date, h, lag_months)
            for h, p in p_direct.items()}
