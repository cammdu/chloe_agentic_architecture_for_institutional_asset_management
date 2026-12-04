"""Per-phase recalibration of the cycle ensemble (Chloe, 4 Dec 2026: "fix calibration").

Problem (real-time test 1992-2014, h = 1): worst one-vs-rest ECE 16.1pp against a 5pp guardrail. The mean
forecast over-weights Recovery (36% vs 33% observed) and under-weights Expansion (25% vs 33%). A single
temperature cannot move probability between phases, so the fix adds one offset per phase.

Map (log-linear recalibration, "vector scaling" with a shared slope):
    q_k = exp(a ln p_k + b_k) / sum_j exp(a ln p_j + b_j),     p floored at 0.002 first
    b_Recession = 0 (reference), so 4 free parameters: a, b_Recovery, b_Expansion, b_Late-cycle
    a = 1, b = 0 leaves the forecast unchanged.
One map is shared by h = 0, 1, 3 (pooled fit), so the map has 4 parameters in total.

Fit (MAP), with priors fixed before any fit:  a ~ N(1, 0.5^2),  b_k ~ N(0, 0.5^2)
    minimise  -sum_{s, h} ln q_{s,h}(y_{s+h})  +  ((a - 1)^2 + sum_k b_k^2) / (2 * 0.5^2)

Walk-forward (no look-ahead): each January at decision date d the map is refitted on every earlier ensemble
forecast (s < d) whose target month s + h is settled (<= d - 24 months), labelled with the real-time cycle
key as of d. Until at least MIN_OBS such forecasts exist for every horizon, the map is the identity.

Pre-registered adoption rule (written before the calibrated forecasts were scored):
    adopt the map only if, on the development window (real time, 1992-2014),
    (1) the worst one-vs-rest ECE at h = 1 falls, and
    (2) the weighted log loss does not rise (calibrated <= uncalibrated).
The 2015-2026 holdout is then scored once for both the frozen champion and the calibrated version.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.optimize import minimize

FLOOR = 0.002
PRIOR_SD = 0.5
MIN_OBS = 60
K = 4


def apply(P: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """q = softmax(a ln p + b), theta = (a, b_0, b_1, b_2); b_3 = 0."""
    a, b = theta[0], np.append(theta[1:], 0.0)
    z = a * np.log(np.maximum(P, FLOOR)) + b
    z -= z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def fit(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """MAP fit of theta on stacked forecasts P (n x 4) and outcomes y (n,)."""
    def obj(t):
        q = apply(P, t)
        nll = -np.sum(np.log(np.maximum(q[np.arange(len(y)), y], 1e-12)))
        return nll + ((t[0] - 1.0) ** 2 + np.sum(t[1:] ** 2)) / (2 * PRIOR_SD ** 2)
    return minimize(obj, IDENTITY.copy(), method="L-BFGS-B").x


def walk_forward(dates: Sequence, P: Dict[int, np.ndarray], label_at, lag_months: int = 24
                 ) -> tuple[Dict[int, np.ndarray], list]:
    """Calibrated forecasts. label_at(d) -> pd.Series of real-time phase indices known at d (settled part used).

    dates: month-end decision dates (pd.DatetimeIndex); P[h]: n x 4 forecasts. Returns ({h: Q_h}, fit log)."""
    import pandas as pd
    dates = pd.DatetimeIndex(dates)
    Q = {h: np.empty_like(P[h]) for h in P}
    theta, log = IDENTITY.copy(), []
    for i, d in enumerate(dates):
        if i == 0 or d.month == 1:
            cut = d - pd.DateOffset(months=lag_months)
            lab = label_at(d)
            Xs, ys, ok = [], [], True
            for h in P:
                tgt = dates[:i] + pd.offsets.MonthEnd(h) if h else dates[:i]
                m = (tgt <= cut) & tgt.isin(lab.index)
                if m.sum() < MIN_OBS:
                    ok = False
                Xs.append(P[h][:i][m]); ys.append(lab.reindex(tgt[m]).to_numpy().astype(int))
            theta = fit(np.vstack(Xs), np.concatenate(ys)) if ok else IDENTITY.copy()
            log.append((d, int(sum(len(v) for v in ys)), np.round(theta, 3).tolist()))
        for h in P:
            Q[h][i] = apply(P[h][i:i + 1], theta)[0]
    return Q, log
