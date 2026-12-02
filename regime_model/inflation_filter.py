"""US inflation state filter: P(High) now and 1 and 3 months ahead.

Design (Chloe, 2 Dec 2026): level with a logistic-style confidence curve, standardised momentum,
and Markov switch odds that rise only with large moves consistent with the switch. The level is
tracked with a Kalman filter so that each month's evidence is counted once (recommended on
2 Dec 2026; pending Chloe's confirmation).

1. Underlying inflation (local level model), x_t = 12-month core PCE inflation, %:
       pi*_t = pi*_{t-1} + eta_t,   eta_t ~ N(0, q)
       x_t   = pi*_t + eps_t,       eps_t ~ N(0, r + s2_rev)
   s2_rev = variance of later revisions to a first-printed 12-month rate (measured on the ALFRED era),
   so first prints are trusted less than final data.
   Kalman recursions (a = predicted mean, P = predicted variance, m/v = filtered):
       a_t = m_{t-1},          P_t = v_{t-1} + q
       K_t = P_t / (P_t + r + s2_rev)
       m_t = a_t + K_t (x_t - a_t),   v_t = (1 - K_t) P_t

2. Level confidence (the logistic-style curve; slope set by the estimated noise, not chosen):
       Lf_t = P(pi*_t > 2 | x_1..x_t)   = Phi((m_t - 2) / sqrt(v_t))
       Lp_t = P(pi*_t > 2 | x_1..x_t-1) = Phi((a_t - 2) / sqrt(P_t))
   The evidence month t adds about High vs Low is the Bayes factor of the Kalman update:
       BF_t = [Lf_t / (1 - Lf_t)] / [Lp_t / (1 - Lp_t)]
   Using BF_t (not Lf_t) inside the Markov filter means a reading that stays at 2.3% for a year
   is not counted as twelve independent pieces of evidence.

3. Markov switching with evidence-driven odds (posteriors from inflation_switches.py, US draws):
       p_up_t   = logistic(alpha_up + beta_up * max(0,  z_t))      Low  -> High
       p_down_t = logistic(alpha_dn + beta_dn * max(0, -z_t))      High -> Low
       z_t      = (x_t - x_{t-6}) / sd(past 6-month changes)
   Forward filter, month by month:
       prior_t(H) = post_{t-1}(H) (1 - p_down_t) + post_{t-1}(L) p_up_t
       post_t(H)  = prior_t(H) BF_t / [prior_t(H) BF_t + 1 - prior_t(H)]
   Months after the last published one have no BF (=1); z is held at its last value.
   Forecast h months ahead: apply the prior_t step h times with the last z.

4. Parameter uncertainty: steps 1-3 run once for each posterior draw (q, r, alpha, beta) and the
   probabilities are averaged:  P(High) = (1/M) sum_m P(High | draw m).

Local level parameters by Gibbs sampling (forward filtering, backward sampling; Carter and Kohn 1994):
       pi*_{1..T} | q, r, x   ~ FFBS
       q | pi*  ~ InvGamma(2 + (T-1)/2, 0.01 + sum (pi*_t - pi*_{t-1})^2 / 2)
       r | pi*  ~ InvGamma(2 + T/2,     0.01 + sum (x_t - pi*_t)^2 / 2)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.special import expit, ndtr

from .inflation_switches import SwitchPosterior, standardised_momentum

THRESHOLD = 2.0
IG_A, IG_B = 2.0, 0.01
PROB_FLOOR = 0.002


# =============================================================================
# Local level model: Gibbs sampler for (q, r)
# =============================================================================

def fit_local_level(x: pd.Series, seed: int = 20261202, n_iter: int = 2000, burn: int = 500,
                    thin: int = 5, extra_obs_var: float = 0.0) -> Dict[str, np.ndarray]:
    """Posterior draws of q (state variance) and r (observation variance) by FFBS Gibbs."""
    rng = np.random.default_rng(seed)
    y = x.dropna().to_numpy(float)
    T = len(y)
    q, r = 0.01, 0.01
    qs, rs = [], []
    for it in range(n_iter):
        R = r + extra_obs_var
        # forward filter
        m = np.empty(T); v = np.empty(T)
        mp, vp = y[0], 1.0                          # diffuse-ish start at the first reading
        for t in range(T):
            if t > 0:
                mp, vp = m[t - 1], v[t - 1] + q
            k = vp / (vp + R)
            m[t] = mp + k * (y[t] - mp)
            v[t] = (1 - k) * vp
        # backward sample:  pi*_t | pi*_{t+1} ~ N(m_t + v_t/(v_t+q) (pi*_{t+1} - m_t), v_t q/(v_t+q))
        s = np.empty(T)
        s[-1] = m[-1] + np.sqrt(v[-1]) * rng.standard_normal()
        for t in range(T - 2, -1, -1):
            g = v[t] / (v[t] + q)
            s[t] = m[t] + g * (s[t + 1] - m[t]) + np.sqrt(v[t] * q / (v[t] + q)) * rng.standard_normal()
        q = 1.0 / rng.gamma(IG_A + (T - 1) / 2.0, 1.0 / (IG_B + 0.5 * np.sum(np.diff(s) ** 2)))
        r = 1.0 / rng.gamma(IG_A + T / 2.0, 1.0 / (IG_B + 0.5 * np.sum((y - s) ** 2)))
        if it >= burn and (it - burn) % thin == 0:
            qs.append(q); rs.append(r)
    return {"q": np.asarray(qs), "r": np.asarray(rs)}


def revision_variance_of_yoy(first_print_yoy: pd.Series, final_yoy: pd.Series) -> float:
    """s2_rev = var(final 12-month rate - first-printed 12-month rate) over months where both exist."""
    d = (final_yoy - first_print_yoy).dropna()
    return float(d.var()) if len(d) > 12 else 0.0


def first_print_yoy(history, yoy_fn) -> pd.Series:
    """12-month rate of each month as computed from the vintage that first published that month
    (ALFRED era only)."""
    rel = history.release_dates()
    rel = rel[rel >= history.first_vintage]
    out = {}
    for r, dates in rel.groupby(rel).groups.items():
        y = yoy_fn(history.as_of(r))
        for d in dates:
            dd = pd.Timestamp(d) + pd.offsets.MonthEnd(0)
            if dd in y.index:
                out[dd] = y[dd]
    return pd.Series(out).sort_index()


# =============================================================================
# Filter
# =============================================================================

@dataclass
class InflationParams:
    q: np.ndarray            # (M,) draws
    r: np.ndarray            # (M,)
    a_up: np.ndarray
    b_up: np.ndarray
    a_dn: np.ndarray
    b_dn: np.ndarray
    s2_rev: float = 0.0

    @classmethod
    def from_posteriors(cls, ll: Dict[str, np.ndarray], up: SwitchPosterior, down: SwitchPosterior,
                        country: str = "US", n_draws: int = 200, s2_rev: float = 0.0) -> "InflationParams":
        """Pair draws by index after thinning each posterior to n_draws evenly spaced draws."""
        def pick(a: np.ndarray) -> np.ndarray:
            idx = np.linspace(0, len(a) - 1, n_draws).round().astype(int)
            return a[idx]
        cu, cd = up.countries.index(country), down.countries.index(country)
        return cls(pick(ll["q"]), pick(ll["r"]), pick(up.draws["alpha"][:, cu]), pick(up.draws["beta"][:, cu]),
                   pick(down.draws["alpha"][:, cd]), pick(down.draws["beta"][:, cd]), s2_rev)


def filter_inflation(x: pd.Series, params: InflationParams, decision_month: pd.Timestamp,
                     horizons=(0, 1, 3)) -> Dict[int, float]:
    """P(High) for decision_month + h, using only the readings in x (already as known on the decision date).

    x: 12-month core inflation indexed by month-end, ending at the last published month (< decision_month).
    Returns {h: P(High at decision_month + h months)}, floored at PROB_FLOOR and 1 - PROB_FLOOR.
    """
    x = x.dropna()
    z = standardised_momentum(x).reindex(x.index)
    y = x.to_numpy(float)
    zz = np.nan_to_num(z.to_numpy(float), nan=0.0)
    M = params.q.size
    R = params.r + params.s2_rev
    q = params.q
    # vectorised over draws
    m = np.full(M, y[0]); v = np.ones(M)
    post_h = np.full(M, 0.5)
    for t in range(len(y)):
        if t == 0:
            a, P = m, v
        else:
            a, P = m, v + q
        k = P / (P + R)
        m = a + k * (y[t] - a)
        v = (1 - k) * P
        lf = np.clip(ndtr((m - THRESHOLD) / np.sqrt(v)), 1e-12, 1 - 1e-12)
        lp = np.clip(ndtr((a - THRESHOLD) / np.sqrt(P)), 1e-12, 1 - 1e-12)
        if t == 0:
            post_h = lf
            continue
        bf = (lf / (1 - lf)) / (lp / (1 - lp))
        p_up = expit(params.a_up + params.b_up * max(0.0, zz[t]))
        p_dn = expit(params.a_dn + params.b_dn * max(0.0, -zz[t]))
        prior = post_h * (1 - p_dn) + (1 - post_h) * p_up
        post_h = prior * bf / (prior * bf + 1 - prior)
    # roll forward from the last published month to decision_month + h, no new evidence
    last = x.index[-1]
    gap = (decision_month.year - last.year) * 12 + (decision_month.month - last.month)
    p_up = expit(params.a_up + params.b_up * max(0.0, zz[-1]))
    p_dn = expit(params.a_dn + params.b_dn * max(0.0, -zz[-1]))
    out: Dict[int, float] = {}
    cur = post_h
    steps_done = 0
    for h in sorted(horizons):
        while steps_done < gap + h:
            cur = cur * (1 - p_dn) + (1 - cur) * p_up
            steps_done += 1
        out[h] = float(np.clip(cur.mean(), PROB_FLOOR, 1 - PROB_FLOOR))
    return out
