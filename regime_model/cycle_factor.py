"""Latent business-cycle factor: Chauvet-style one-factor dynamic factor model on the four coincident series.

Inputs, each as published on the decision date (pit_data), monthly growth rates:
    g_{i,t} = 100 * ln(X_{i,t} / X_{i,t-1})      X = payrolls, industrial production,
                                                  real income ex transfers, real manufacturing and trade sales
Standardised with the mean and sd of the months available at the refit date:
    y_{i,t} = (g_{i,t} - mean_i) / sd_i

Model (Stock and Watson 1991; Chauvet 1998 without the switching, which lives in cycle_model.py):
    y_{i,t} = lambda_i f_t + e_{i,t},     e_{i,t} ~ N(0, sigma_i^2)          measurement
    f_t     = phi f_{t-1} + w_t,          w_t ~ N(0, 1)                      factor (unit innovation variance
                                                                              fixes the scale)
Missing values (series not yet published, the "ragged edge", or before a series starts) are skipped in
the Kalman update, so the factor at the latest month uses whatever is out by the decision date.

Kalman filter (scalar state), with only the series observed at t in the update, one at a time:
    a = phi m_{t-1},  P = phi^2 v_{t-1} + 1
    for each observed i:  F = lambda_i^2 P + sigma_i^2,  K = P lambda_i / F
                          a <- a + K (y_{i,t} - lambda_i a),   P <- (1 - K lambda_i) P
    m_t = a, v_t = P

Gibbs sampler for (lambda, sigma^2, phi), seeded:
    f_{1..T} | .         ~ forward filter, backward sample
                           f_t | f_{t+1} ~ N(m_t + v_t phi/(phi^2 v_t + 1) (f_{t+1} - phi m_t),  v_t / (phi^2 v_t + 1))
    lambda_i | f, s_i^2  ~ N(Vb sum_t f_t y_{i,t} / s_i^2, Vb),  Vb = 1 / (sum_t f_t^2 / s_i^2 + 1)      prior N(0, 1)
                           lambda_1 (payrolls) is kept > 0 so that a higher factor means stronger activity
    s_i^2 | f, lambda_i  ~ InvGamma(2 + n_i/2, 0.5 + sum_t (y_{i,t} - lambda_i f_t)^2 / 2)
    phi | f              ~ N(Vp sum f_t f_{t-1}, Vp) truncated to (-1, 1),  Vp = 1/(sum f_{t-1}^2 + 1)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from .answer_keys import to_month_end
from .inflation_switches import _trunc_normal_pos

COINCIDENT = ("PAYEMS", "INDPRO", "W875RX1", "CMRMTSPL")


def growth_panel(levels: Dict[str, pd.Series]) -> pd.DataFrame:
    """g_{i,t} = 100 ln(X_t / X_{t-1}) per series, month-end index, NaN where not available."""
    cols = {}
    for k in COINCIDENT:
        s = to_month_end(levels[k]).asfreq("ME")
        cols[k] = 100.0 * np.log(s / s.shift(1))
    return pd.DataFrame(cols)


@dataclass
class FactorParams:
    lam: np.ndarray      # (M, N)
    sig2: np.ndarray     # (M, N)
    phi: np.ndarray      # (M,)
    mean: np.ndarray     # (N,) standardisation used at fit time
    sd: np.ndarray       # (N,)


def _kalman(Y: np.ndarray, lam: np.ndarray, sig2: np.ndarray, phi: float):
    T, N = Y.shape
    m = np.empty(T); v = np.empty(T)
    mp, vp = 0.0, 1.0 / max(1e-6, 1 - phi ** 2)
    for t in range(T):
        if t > 0:
            mp, vp = phi * m[t - 1], phi ** 2 * v[t - 1] + 1.0
        a, P = mp, vp
        for i in range(N):
            y = Y[t, i]
            if np.isnan(y):
                continue
            F = lam[i] ** 2 * P + sig2[i]
            K = P * lam[i] / F
            a = a + K * (y - lam[i] * a)
            P = (1 - K * lam[i]) * P
        m[t], v[t] = a, P
    return m, v


def fit_factor(g: pd.DataFrame, seed: int = 20261202, n_iter: int = 1500, burn: int = 500, thin: int = 5) -> FactorParams:
    rng = np.random.default_rng(seed)
    mean, sd = g.mean().to_numpy(), g.std().to_numpy()
    Y = ((g - mean) / sd).to_numpy(float)
    T, N = Y.shape
    lam = np.full(N, 0.7); sig2 = np.full(N, 0.5); phi = 0.5
    keep: Dict[str, List] = {"lam": [], "sig2": [], "phi": []}
    obs = ~np.isnan(Y)
    for it in range(n_iter):
        m, v = _kalman(Y, lam, sig2, phi)
        f = np.empty(T)
        f[-1] = m[-1] + np.sqrt(v[-1]) * rng.standard_normal()
        for t in range(T - 2, -1, -1):
            den = phi ** 2 * v[t] + 1.0
            f[t] = m[t] + v[t] * phi / den * (f[t + 1] - phi * m[t]) + np.sqrt(v[t] / den) * rng.standard_normal()
        for i in range(N):
            o = obs[:, i]
            fi, yi = f[o], Y[o, i]
            Vb = 1.0 / (fi @ fi / sig2[i] + 1.0)
            mb = Vb * (fi @ yi) / sig2[i]
            lam[i] = _trunc_normal_pos(np.array([mb]), np.array([np.sqrt(Vb)]), rng)[0] if i == 0 \
                else mb + np.sqrt(Vb) * rng.standard_normal()
            res = yi - lam[i] * fi
            sig2[i] = 1.0 / rng.gamma(2.0 + o.sum() / 2.0, 1.0 / (0.5 + 0.5 * res @ res))
        Vp = 1.0 / (f[:-1] @ f[:-1] + 1.0)
        mp = Vp * (f[1:] @ f[:-1])
        for _ in range(100):                       # rejection to (-1, 1); stationary factor
            phi_new = mp + np.sqrt(Vp) * rng.standard_normal()
            if abs(phi_new) < 1:
                phi = phi_new
                break
        if it >= burn and (it - burn) % thin == 0:
            keep["lam"].append(lam.copy()); keep["sig2"].append(sig2.copy()); keep["phi"].append(phi)
    return FactorParams(np.asarray(keep["lam"]), np.asarray(keep["sig2"]), np.asarray(keep["phi"]), mean, sd)


def filtered_factor(g: pd.DataFrame, p: FactorParams, n_draws: int = 50) -> pd.DataFrame:
    """Filtered factor mean and variance per month, averaged over parameter draws (law of total variance):
         mean_t = (1/M) sum m_t^(k),   var_t = (1/M) sum v_t^(k) + var_k(m_t^(k))."""
    Y = ((g - p.mean) / p.sd).to_numpy(float)
    idx = np.linspace(0, len(p.phi) - 1, min(n_draws, len(p.phi))).round().astype(int)
    ms, vs = [], []
    for k in idx:
        m, v = _kalman(Y, p.lam[k], p.sig2[k], p.phi[k])
        ms.append(m); vs.append(v)
    ms, vs = np.asarray(ms), np.asarray(vs)
    return pd.DataFrame({"f": ms.mean(0), "f_var": vs.mean(0) + ms.var(0)}, index=g.index)
