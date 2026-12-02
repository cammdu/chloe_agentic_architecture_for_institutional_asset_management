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


# =============================================================================
# Version 2 (Chloe, 2 Dec 2026): local linear trend on monthly, non-overlapping readings
# =============================================================================
#
# Why: consecutive 12-month rates share 11 of their 12 months, so their errors are strongly
# correlated and a Kalman filter that assumes independent noise still over-counts them. Monthly
# annualised changes do not overlap. The filter also tracks a slope, so "rising" comes from the same
# posterior as the level instead of reusing raw readings.
#
# Observation (y_t = 1200 ln(P_t / P_{t-1}), annualised monthly core PCE inflation, %):
#     y_t     = mu_t + eps_t,                 eps_t  ~ N(0, r + s2_rev_m)
# State:
#     mu_t    = mu_{t-1} + b_{t-1} + eta_t,   eta_t  ~ N(0, q_mu)     underlying inflation, % a year
#     b_t     = b_{t-1} + zeta_t,             zeta_t ~ N(0, q_b)      trend, pp per month
# In matrix form s_t = [mu_t, b_t]',  s_t = F s_{t-1} + w_t,  F = [[1, 1], [0, 1]],  W = diag(q_mu, q_b);
#                y_t = H s_t + eps_t,  H = [1, 0].
# Kalman recursions (a, P predicted; m, V filtered):
#     a_t = F m_{t-1},   P_t = F V_{t-1} F' + W
#     v_t = y_t - H a_t (the innovation: the only new information in month t),  S_t = H P_t H' + R
#     K_t = P_t H' / S_t,   m_t = a_t + K_t v_t,   V_t = (I - K_t H) P_t
# Probabilities (Chloe's formulas):
#     P(High)_t   = Phi((m_mu,t - 2) / sqrt(V_mu,t))          underlying inflation above 2%
#     P(rising)_t = Phi(m_b,t / sqrt(V_b,t))                  trend above zero
# The Markov layer receives only the Bayes factor of the update, BF_t = odds(filtered) / odds(predicted)
# of mu_t > 2, as in version 1. Switch odds use the historically standardised trend
#     z_t = m_b,t / sd(m_b,1..t-1)   (expanding, >= 60 months), in place of the raw momentum.
# The switch-odds coefficients are the G7 posteriors fitted on 12-month-rate momentum (the G7 series
# exist only as 12-month rates); both drivers are standardised moves, so the scales match by design.
#
# Gibbs sampler (FFBS for the 2-d state, then conjugate variances):
#     s_{1..T} | q_mu, q_b, r, y ~ FFBS:  s_t | s_{t+1} ~ N(m_t + J_t (s_{t+1} - F m_t), V_t - J_t F V_t),
#                                         J_t = V_t F' (F V_t F' + W)^-1
#     q_mu | s ~ InvGamma(2 + (T-1)/2, 0.01   + sum (mu_t - mu_{t-1} - b_{t-1})^2 / 2)
#     q_b  | s ~ InvGamma(2 + (T-1)/2, 0.0001 + sum (b_t - b_{t-1})^2 / 2)     (prior mean 1e-4: sd of
#                                                   monthly trend changes about 0.01 pp, i.e. a slow trend)
#     r    | s ~ InvGamma(2 + T/2,     0.01   + sum (y_t - mu_t)^2 / 2)

IG_B_TREND = 0.0001
F_LLT = np.array([[1.0, 1.0], [0.0, 1.0]])


def monthly_annualised(level: pd.Series) -> pd.Series:
    """y_t = 1200 ln(P_t / P_{t-1}), indexed by month-end."""
    from .answer_keys import to_month_end
    p = to_month_end(level)
    return (1200.0 * np.log(p / p.shift(1))).dropna()


def _llt_init(y: np.ndarray):
    return np.array([np.mean(y[:12]), 0.0]), np.diag([4.0, 0.01])   # vague start: sd 2pp level, 0.1pp/month trend


def fit_local_trend(y: pd.Series, seed: int = 20261202, n_iter: int = 2000, burn: int = 500, thin: int = 5,
                    extra_obs_var: float = 0.0) -> Dict[str, np.ndarray]:
    """Posterior draws of q_mu, q_b, r for the local linear trend model by FFBS Gibbs."""
    rng = np.random.default_rng(seed)
    y = y.dropna().to_numpy(float)
    T = len(y)
    q_mu, q_b, r = 0.01, 1e-4, 4.0
    m0, V0 = _llt_init(y)
    out = {"q_mu": [], "q_b": [], "r": []}
    m = np.empty((T, 2)); V = np.empty((T, 2, 2))
    for it in range(n_iter):
        W = np.diag([q_mu, q_b]); R = r + extra_obs_var
        a, P = m0, V0
        for t in range(T):
            if t > 0:
                a, P = F_LLT @ m[t - 1], F_LLT @ V[t - 1] @ F_LLT.T + W
            S = P[0, 0] + R
            K = P[:, 0] / S
            m[t] = a + K * (y[t] - a[0])
            V[t] = P - np.outer(K, P[0, :])
        s = np.empty((T, 2))
        s[-1] = rng.multivariate_normal(m[-1], 0.5 * (V[-1] + V[-1].T))
        for t in range(T - 2, -1, -1):
            Pn = F_LLT @ V[t] @ F_LLT.T + W
            J = V[t] @ F_LLT.T @ np.linalg.inv(Pn)
            mean = m[t] + J @ (s[t + 1] - F_LLT @ m[t])
            cov = V[t] - J @ F_LLT @ V[t]
            s[t] = rng.multivariate_normal(mean, 0.5 * (cov + cov.T) + 1e-12 * np.eye(2))
        e_mu = s[1:, 0] - s[:-1, 0] - s[:-1, 1]
        e_b = np.diff(s[:, 1])
        q_mu = 1.0 / rng.gamma(IG_A + (T - 1) / 2.0, 1.0 / (IG_B + 0.5 * e_mu @ e_mu))
        q_b = 1.0 / rng.gamma(IG_A + (T - 1) / 2.0, 1.0 / (IG_B_TREND + 0.5 * e_b @ e_b))
        r = 1.0 / rng.gamma(IG_A + T / 2.0, 1.0 / (IG_B + 0.5 * np.sum((y - s[:, 0]) ** 2)))
        if it >= burn and (it - burn) % thin == 0:
            out["q_mu"].append(q_mu); out["q_b"].append(q_b); out["r"].append(r)
    return {k: np.asarray(v) for k, v in out.items()}


@dataclass
class TrendParams:
    q_mu: np.ndarray         # (M,) draws
    q_b: np.ndarray
    r: np.ndarray
    a_up: np.ndarray
    b_up: np.ndarray
    a_dn: np.ndarray
    b_dn: np.ndarray
    s2_rev: float = 0.0      # revision variance of a first-printed monthly annualised rate

    @classmethod
    def from_posteriors(cls, lt: Dict[str, np.ndarray], up: SwitchPosterior, down: SwitchPosterior,
                        country: str = "US", n_draws: int = 200, s2_rev: float = 0.0) -> "TrendParams":
        def pick(a: np.ndarray) -> np.ndarray:
            return a[np.linspace(0, len(a) - 1, n_draws).round().astype(int)]
        cu, cd = up.countries.index(country), down.countries.index(country)
        return cls(pick(lt["q_mu"]), pick(lt["q_b"]), pick(lt["r"]), pick(up.draws["alpha"][:, cu]),
                   pick(up.draws["beta"][:, cu]), pick(down.draws["alpha"][:, cd]), pick(down.draws["beta"][:, cd]),
                   s2_rev)


def filter_inflation_trend(y: pd.Series, params: TrendParams, decision_month: pd.Timestamp,
                           horizons=(0, 1, 3), min_history: int = 60) -> Dict[str, object]:
    """Version 2 filter. y: monthly annualised core inflation (as known on the decision date), ending at
    the last published month (< decision_month). Vectorised over the M posterior draws.
    Returns {"high": {h: P(High at decision_month + h)}, "rising": P(trend > 0) at the last published
    month, "level": posterior mean of mu, "level_sd": its sd, "trend": posterior mean of b (pp/month)}."""
    y = y.dropna()
    yy = y.to_numpy(float)
    T, M = len(yy), params.q_mu.size
    R = params.r + params.s2_rev
    m0, V0 = _llt_init(yy)
    m = np.tile(m0, (M, 1)); V = np.tile(V0, (M, 1, 1))
    b_hist = np.full((T, M), np.nan)
    post_h = np.full(M, 0.5)
    zt = np.zeros(M)
    for t in range(T):
        if t == 0:
            a, P = m, V
        else:
            a = m @ F_LLT.T
            P = np.einsum("ij,mjk,lk->mil", F_LLT, V, F_LLT)
            P[:, 0, 0] += params.q_mu; P[:, 1, 1] += params.q_b
        S = P[:, 0, 0] + R
        K = P[:, :, 0] / S[:, None]
        m = a + K * (yy[t] - a[:, 0])[:, None]
        V = P - np.einsum("mi,mj->mij", K, P[:, 0, :])
        b_hist[t] = m[:, 1]
        lf = np.clip(ndtr((m[:, 0] - THRESHOLD) / np.sqrt(V[:, 0, 0])), 1e-12, 1 - 1e-12)
        lp = np.clip(ndtr((a[:, 0] - THRESHOLD) / np.sqrt(P[:, 0, 0])), 1e-12, 1 - 1e-12)
        if t == 0:
            post_h = lf
            continue
        # z_t = m_b,t / sd(m_b,1..t-1); 0 (base odds) until min_history months exist
        if t >= min_history:
            sd_b = np.std(b_hist[:t], axis=0, ddof=1)
            zt = np.where(sd_b > 0, m[:, 1] / np.where(sd_b > 0, sd_b, 1.0), 0.0)   # flat history: no information
        else:
            zt = np.zeros(M)
        bf = (lf / (1 - lf)) / (lp / (1 - lp))
        p_up = expit(params.a_up + params.b_up * np.maximum(0.0, zt))
        p_dn = expit(params.a_dn + params.b_dn * np.maximum(0.0, -zt))
        prior = post_h * (1 - p_dn) + (1 - post_h) * p_up
        post_h = prior * bf / (prior * bf + 1 - prior)
    last = y.index[-1]
    gap = (decision_month.year - last.year) * 12 + (decision_month.month - last.month)
    p_up = expit(params.a_up + params.b_up * np.maximum(0.0, zt))
    p_dn = expit(params.a_dn + params.b_dn * np.maximum(0.0, -zt))
    high: Dict[int, float] = {}
    cur, done = post_h, 0
    for h in sorted(horizons):
        while done < gap + h:
            cur = cur * (1 - p_dn) + (1 - cur) * p_up
            done += 1
        high[h] = float(np.clip(cur.mean(), PROB_FLOOR, 1 - PROB_FLOOR))
    # mixtures over draws: mean of per-draw probabilities; level moments by the law of total variance
    rising = float(np.mean(ndtr(m[:, 1] / np.sqrt(V[:, 1, 1]))))
    level_sd = float(np.sqrt(np.mean(V[:, 0, 0]) + np.var(m[:, 0])))
    return {"high": high, "rising": rising, "level": float(m[:, 0].mean()), "level_sd": level_sd,
            "trend": float(m[:, 1].mean())}
