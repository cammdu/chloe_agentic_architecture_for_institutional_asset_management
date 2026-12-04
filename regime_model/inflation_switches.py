"""How much evidence an inflation switch needs: hierarchical logistic switch odds over the G7.

Decided 2 Dec 2026 (design doc, "Estimating the switch odds"). Two separate models, one per direction.

Data per country c and month t (t-1 state known from the answer key):
    pi_{c,t}  = 12-month core inflation, %          (US: core PCE; others: OECD core CPI)
    m_{c,t}   = pi_{c,t} - pi_{c,t-6}               6-month change in the 12-month rate, pp
    z_{c,t}   = m_{c,t} / sd(m_{c,1..t-1})          standardised on that country's past only
                                                    (expanding window, >= 60 months of history)
    Up model   rows: state_{t-1} = Low,   y = 1{state_t = High},  x = max(0,  z_{c,t})
    Down model rows: state_{t-1} = High,  y = 1{state_t = Low},   x = max(0, -z_{c,t})

    Only moves in the direction of the switch raise its odds (Chloe's "consistent with that
    transition"); the other direction enters as x = 0, i.e. the base odds.

Model (same form for each direction):
    logit P(y_i = 1) = psi_i = alpha_{c(i)} + beta_{c(i)} * x_i + gamma_{year(i)}
    alpha_c  ~ N(mu_a, tau_a^2)                       country base odds, partially pooled
    beta_c   ~ N(mu_b, tau_b^2) truncated to [0, inf) country slope, partially pooled, never negative
    gamma_y  ~ N(0, tau_g^2)                          shared calendar-year effect (global shocks)
    mu_a ~ N(logit 0.01, 2^2),  mu_b ~ N(0, 2^2)
    tau_a^2, tau_g^2 ~ InvGamma(2, 0.25) (prior mean 0.25, i.e. sd about 0.5);  tau_b ~ same, via MH

Gibbs sampler with Polya-Gamma augmentation (exact conditionals, reproducible from the seed):
    omega_i | psi_i           ~ PG(1, psi_i);   kappa_i = y_i - 1/2
    alpha_c | .               ~ N(m, 1/P),  P = sum_{i in c} omega_i + 1/tau_a^2
                                             m = [sum_{i in c} (kappa_i - omega_i (beta_c x_i + gamma_y)) + mu_a/tau_a^2] / P
    beta_c  | .               ~ N(m, 1/P) truncated to [0, inf)
                                             P = sum omega_i x_i^2 + 1/tau_b^2
                                             m = [sum x_i (kappa_i - omega_i (alpha_c + gamma_y)) + mu_b/tau_b^2] / P
    gamma_y | .               ~ N(m, 1/P),  P = sum_{i in y} omega_i + 1/tau_g^2
                                             m = sum_{i in y} (kappa_i - omega_i (alpha_c + beta_c x_i)) / P
    mu_a    | .               ~ N(m, 1/P),  P = C/tau_a^2 + 1/2^2,   m = [sum alpha_c / tau_a^2 + logit(0.01)/4] / P
    tau_a^2 | .               ~ InvGamma(2 + C/2, 0.25 + sum (alpha_c - mu_a)^2 / 2)
    tau_g^2 | .               ~ InvGamma(2 + Y/2, 0.25 + sum gamma_y^2 / 2)
    (mu_b, log tau_b) | .     random-walk Metropolis (step 0.25) on
                              log p = log N(mu_b; 0, 4) + log InvGamma(tau_b^2; 2, 0.25) + log tau_b^2 (Jacobian)
                                      + sum_c [ log N(beta_c; mu_b, tau_b^2) - log Phi(mu_b / tau_b) ]
                              (the truncation normaliser Phi depends on mu_b, tau_b, so this block is not conjugate)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.special import expit, log_ndtr, ndtri

from .answer_keys import inflation_key
from .polya_gamma import pg1

MOMENTUM_LAG = 6
MIN_HISTORY = 60
PRIOR_MU_A = float(np.log(0.01 / 0.99))
PRIOR_SD_MU = 2.0
IG_A, IG_B = 2.0, 0.25


# =============================================================================
# Data
# =============================================================================

def standardised_momentum(pi: pd.Series, lag: int = MOMENTUM_LAG, min_history: int = MIN_HISTORY) -> pd.Series:
    """z_t = (pi_t - pi_{t-lag}) / sd(m_1..m_{t-1}), expanding window; NaN until min_history past values."""
    m = pi - pi.shift(lag)
    sd = m.expanding(min_periods=min_history).std().shift(1)      # uses months strictly before t
    z = (m / sd).replace([np.inf, -np.inf], np.nan)            # sd = 0 (a flat history): no information
    return z.rename("z")


def switch_rows(pi_by_country: Dict[str, pd.Series], direction: str,
                labels_by_country: Dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """Rows (country, date, year, x, y) for the up or down model."""
    out = []
    for c, pi in pi_by_country.items():
        pi = pi.dropna()
        state = labels_by_country[c] if labels_by_country else inflation_key(pi)
        z = standardised_momentum(pi)
        df = pd.DataFrame({"prev": state.shift(1), "now": state, "z": z}).dropna()
        if direction == "up":
            df = df[df["prev"] == 0]
            df["y"] = (df["now"] == 1).astype(int)
            df["x"] = np.maximum(0.0, df["z"])
        else:
            df = df[df["prev"] == 1]
            df["y"] = (df["now"] == 0).astype(int)
            df["x"] = np.maximum(0.0, -df["z"])
        df["country"] = c
        df["year"] = df.index.year
        out.append(df[["country", "year", "x", "y"]])
    return pd.concat(out).rename_axis("date").reset_index()


# =============================================================================
# Sampler
# =============================================================================

def _trunc_normal_pos(mean: np.ndarray, sd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """N(mean, sd^2) truncated to [0, inf).

    Inverse CDF on the upper tail, written with survival functions so it stays exact even when
    the mean is many sd below 0 (a plain inverse CDF would round to 1 and return exactly 0):
        a = -mean/sd,  S(a) = Phi(-a),  x = mean + sd * (-Phi^-1(U * S(a)))   with U ~ Uniform(0,1)
    For a > 0 this is computed on the log scale: log(U*S(a)) = log U + log Phi(-a)."""
    a = -np.asarray(mean, float) / np.asarray(sd, float)
    log_tail = np.log(rng.uniform(size=a.shape)) + log_ndtr(-a)
    # Phi^-1 of a tiny probability: use ndtri on exp(log p) when representable, else the asymptotic
    # inverse of Mills' ratio:  -Phi^-1(p) ~ sqrt(-2 log p - log(-2 log p) - log(2 pi))
    p = np.exp(log_tail)
    q = np.where(p > 1e-300, -ndtri(np.maximum(p, 1e-300)),
                 np.sqrt(np.maximum(-2 * log_tail - np.log(np.maximum(-2 * log_tail, 1e-300)) - np.log(2 * np.pi), 0)))
    return np.maximum(np.asarray(mean, float) + np.asarray(sd, float) * q, 0.0)


def _log_hyper_b(mu: float, tau2: float, beta: np.ndarray) -> float:
    tau = np.sqrt(tau2)
    lp = -0.5 * mu ** 2 / PRIOR_SD_MU ** 2
    lp += -(IG_A + 1) * np.log(tau2) - IG_B / tau2 + np.log(tau2)          # InvGamma prior + Jacobian of log tau
    lp += np.sum(-0.5 * np.log(tau2) - 0.5 * (beta - mu) ** 2 / tau2) - beta.size * log_ndtr(mu / tau)
    return float(lp)


@dataclass
class SwitchPosterior:
    direction: str
    countries: List[str]
    years: np.ndarray
    draws: Dict[str, np.ndarray] = field(default_factory=dict)   # name -> (n_draws, ...) array
    seed: int = 0

    def switch_prob(self, country: str, x: np.ndarray, year_effect: str = "zero") -> np.ndarray:
        """P(switch) per draw (rows) and x (columns) for a country, with the year effect set to 0
        (its prior mean: a new year's global shock is unknown in real time)."""
        c = self.countries.index(country)
        a = self.draws["alpha"][:, c][:, None]
        b = self.draws["beta"][:, c][:, None]
        return expit(a + b * np.asarray(x, float)[None, :])

    def summary(self) -> pd.DataFrame:
        rows = []
        for j, c in enumerate(self.countries):
            for name in ("alpha", "beta"):
                d = self.draws[name][:, j]
                rows.append({"direction": self.direction, "country": c, "param": name, "mean": d.mean(),
                             "sd": d.std(), "q05": np.quantile(d, 0.05), "q95": np.quantile(d, 0.95)})
        for name in ("mu_a", "tau_a", "mu_b", "tau_b", "tau_g"):
            d = self.draws[name]
            rows.append({"direction": self.direction, "country": "pooled", "param": name, "mean": d.mean(),
                         "sd": d.std(), "q05": np.quantile(d, 0.05), "q95": np.quantile(d, 0.95)})
        return pd.DataFrame(rows)


def fit_switch_model(rows: pd.DataFrame, direction: str, seed: int = 20261202,
                     n_iter: int = 4000, burn: int = 1000, thin: int = 5) -> SwitchPosterior:
    """Gibbs sampler for the model in the module docstring. Deterministic given rows and seed."""
    rng = np.random.default_rng(seed)
    countries = sorted(rows["country"].unique())
    years = np.sort(rows["year"].unique())
    ci = rows["country"].map({c: i for i, c in enumerate(countries)}).to_numpy()
    yi = np.searchsorted(years, rows["year"].to_numpy())
    x = rows["x"].to_numpy(float)
    y = rows["y"].to_numpy(float)
    kappa = y - 0.5
    C, Y = len(countries), len(years)

    alpha = np.full(C, PRIOR_MU_A)
    beta = np.full(C, 0.5)
    gamma = np.zeros(Y)
    mu_a, tau2_a, mu_b, tau2_b, tau2_g = PRIOR_MU_A, 0.25, 0.5, 0.25, 0.25
    keep = {k: [] for k in ("alpha", "beta", "gamma", "mu_a", "tau_a", "mu_b", "tau_b", "tau_g")}
    accepted = 0
    step = 0.25          # Metropolis step; during burn-in it is scaled every 100 iterations towards
    window_acc = 0       # a 30-45% acceptance rate, then frozen, so kept draws are a valid chain

    for it in range(n_iter):
        psi = alpha[ci] + beta[ci] * x + gamma[yi]
        omega = pg1(psi, rng)

        # alpha_c
        r = kappa - omega * (beta[ci] * x + gamma[yi])
        P = np.bincount(ci, omega, C) + 1.0 / tau2_a
        m = (np.bincount(ci, r, C) + mu_a / tau2_a) / P
        alpha = m + rng.standard_normal(C) / np.sqrt(P)

        # beta_c (truncated at 0)
        r = x * (kappa - omega * (alpha[ci] + gamma[yi]))
        P = np.bincount(ci, omega * x * x, C) + 1.0 / tau2_b
        m = (np.bincount(ci, r, C) + mu_b / tau2_b) / P
        beta = _trunc_normal_pos(m, 1.0 / np.sqrt(P), rng)

        # gamma_y
        r = kappa - omega * (alpha[ci] + beta[ci] * x)
        P = np.bincount(yi, omega, Y) + 1.0 / tau2_g
        gamma = np.bincount(yi, r, Y) / P + rng.standard_normal(Y) / np.sqrt(P)

        # mu_a, tau_a^2, tau_g^2 (conjugate)
        P = C / tau2_a + 1.0 / PRIOR_SD_MU ** 2
        mu_a = (alpha.sum() / tau2_a + PRIOR_MU_A / PRIOR_SD_MU ** 2) / P + rng.standard_normal() / np.sqrt(P)
        tau2_a = 1.0 / rng.gamma(IG_A + C / 2.0, 1.0 / (IG_B + 0.5 * np.sum((alpha - mu_a) ** 2)))
        tau2_g = 1.0 / rng.gamma(IG_A + Y / 2.0, 1.0 / (IG_B + 0.5 * np.sum(gamma ** 2)))

        # mu_b, tau_b (Metropolis on mu_b and log tau_b^2)
        prop_mu = mu_b + step * rng.standard_normal()
        prop_t2 = tau2_b * np.exp(step * rng.standard_normal())
        log_ratio = _log_hyper_b(prop_mu, prop_t2, beta) - _log_hyper_b(mu_b, tau2_b, beta)
        if np.log(rng.uniform()) < log_ratio:
            mu_b, tau2_b = prop_mu, prop_t2
            accepted += 1
            window_acc += 1
        if it < burn and (it + 1) % 100 == 0:
            rate = window_acc / 100.0
            step *= 1.2 if rate > 0.45 else (0.8 if rate < 0.30 else 1.0)
            window_acc = 0

        if it >= burn and (it - burn) % thin == 0:
            keep["alpha"].append(alpha.copy()); keep["beta"].append(beta.copy()); keep["gamma"].append(gamma.copy())
            keep["mu_a"].append(mu_a); keep["tau_a"].append(np.sqrt(tau2_a))
            keep["mu_b"].append(mu_b); keep["tau_b"].append(np.sqrt(tau2_b)); keep["tau_g"].append(np.sqrt(tau2_g))

    post = SwitchPosterior(direction, countries, years, {k: np.asarray(v) for k, v in keep.items()}, seed)
    post.draws["mh_acceptance"] = np.array([accepted / n_iter])
    return post


def split_rhat(chains: List[np.ndarray]) -> float:
    """Split R-hat (Gelman et al. 2013) for one scalar parameter from >= 2 chains of equal length.
    Each chain is cut in half; W = mean within-half variance, B = n * variance of half means,
    R-hat = sqrt(((n-1)/n * W + B/n) / W)."""
    halves = []
    for ch in chains:
        n = len(ch) // 2
        halves += [ch[:n], ch[n:2 * n]]
    h = np.array(halves)
    n = h.shape[1]
    W = h.var(axis=1, ddof=1).mean()
    B = n * h.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))
