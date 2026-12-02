"""Bayesian regime model for the four cycle phases: Markov switching on the latent factor and slack.

Phases j in {Recovery, Expansion, Late-cycle, Recession}, labelled by answer_keys.cycle_key for training.

Evidence vector at month t (K = 3), as known on the decision date:
    e_t = [ f_t,                       latent activity factor (cycle_factor.py), filtered mean
            u_t - u*_t,                unemployment gap, pp (UNRATE minus CBO NROU)
            (u_t - u*_t) - (u_{t-3} - u*_{t-3}) ]   3-month change in the gap, pp

Emissions: regime-switching VAR(1) with a shared diagonal autoregression, so persistent evidence
is not counted afresh every month (each month contributes only its surprise):
    e_t = mu_{S_t} + Phi (e_{t-1} - mu_{S_{t-1}}) + u_t,     Phi = diag(rho_1..rho_K)
    u_t | S_t, lambda_t ~ N(0, Sigma_{S_t} / lambda_t),       lambda_t ~ Gamma(nu/2, nu/2),  nu = 5
    i.e. u_t is multivariate Student-t with 5 degrees of freedom: a wild month (2020) weakens a phase
    instead of eliminating it.
    In the filter the factor's own uncertainty is added: Sigma_j[0,0] + f_var_t.

Switch odds (time-varying, driven by leading evidence), for each origin phase i:
    P(leave i at t) = logistic(a_i + b_i' x_t),  x_t = standardised [10y-3m curve, Baa-10y spread, NFCI]
    P(go to j | leave i) = pi_ij,  Dirichlet(c_ij + n_ij), prior c = 2 for the next phase in the usual
                           order (Recovery->Expansion->Late-cycle->Recession->Recovery), 0.5 otherwise
    Standardisation of x uses means and sds known at the refit date; NFCI before 1973 is set to 0 (its mean).

Gibbs sampler given the labels (training months only, seeded):
    1. mu | rest:    generalised least squares on  w_t = e_t - Phi e_{t-1} = A_t mu + u_t,
                     A_t = [I in block S_t] - [Phi in block S_{t-1}],   weights lambda_t Sigma_{S_t}^-1,
                     prior mu ~ N(0, 4 I).   Precision = sum A' (lambda Sigma^-1) A + I/4
    2. rho | rest:   d_t = e_t - mu_{S_t} = D_t rho + u_t,  D_t = diag(e_{t-1} - mu_{S_{t-1}}),  prior N(0.5, 0.25 I)
    3. Sigma_j:      InvWishart(nu0 + n_j, Psi0 + sum_{t in j} lambda_t u_t u_t'),  nu0 = K + 12,
                     Psi0 = (nu0 - K - 1) * pooled residual covariance  (shrinks rare phases toward the pool)
    4. lambda_t:     Gamma((nu + K)/2, rate (nu + u_t' Sigma^-1 u_t)/2)
    5. switch odds:  Polya-Gamma logistic per origin phase (same augmentation as inflation_switches.py),
                     priors a_i ~ N(-3, 2^2), b_i ~ N(0, I)

Forward filter (Hamilton 1989, with the VAR(1) emission depending on S_{t-1} and S_t):
    joint_t(i, j) = post_{t-1}(i) * P_ij(x_t) * t5(e_t; mu_j + Phi (e_{t-1} - mu_i), Sigma_j)
    post_t(j)     = sum_i joint_t(i, j) / sum_{i,j} joint_t(i, j)
    Months after the last observed e: post_{t+1} = post_t P(x_last); forecasts likewise.
    Run once per posterior draw and averaged; probabilities floored at 0.2% and renormalised.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln

from .answer_keys import PHASES
from .polya_gamma import pg1

NU = 5.0
K_EVID = 3
NEXT = {0: 1, 1: 2, 2: 3, 3: 0}      # usual order of phases
PROB_FLOOR = 0.002


def _invwishart(rng: np.random.Generator, df: float, scale: np.ndarray) -> np.ndarray:
    """Draw from InvWishart(df, scale) via Bartlett: W ~ Wishart(df, scale^-1), return W^-1."""
    k = scale.shape[0]
    L = np.linalg.cholesky(np.linalg.inv(scale))
    A = np.zeros((k, k))
    for i in range(k):
        A[i, i] = np.sqrt(rng.chisquare(df - i))
        A[i, :i] = rng.standard_normal(i)
    W = L @ A @ A.T @ L.T
    return np.linalg.inv(W)


def _mvt_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray, nu: float = NU) -> np.ndarray:
    """log t_nu(x; mean, cov) for rows of x (mean broadcastable):
       lgamma((nu+k)/2) - lgamma(nu/2) - k/2 log(nu pi) - 1/2 log|cov| - (nu+k)/2 log(1 + d'cov^-1 d / nu)."""
    k = x.shape[-1]
    d = x - mean
    L = np.linalg.cholesky(cov)
    sol = np.linalg.solve(L, d.T).T if d.ndim > 1 else np.linalg.solve(L, d)
    maha = np.sum(sol ** 2, axis=-1)
    logdet = 2 * np.sum(np.log(np.diag(L)))
    return gammaln((nu + k) / 2) - gammaln(nu / 2) - 0.5 * k * np.log(nu * np.pi) - 0.5 * logdet \
        - 0.5 * (nu + k) * np.log1p(maha / nu)


@dataclass
class CycleParams:
    mu: np.ndarray       # (M, 4, K)
    rho: np.ndarray      # (M, K)
    Sigma: np.ndarray    # (M, 4, K, K)
    a: np.ndarray        # (M, 4)
    b: np.ndarray        # (M, 4, D)
    pi: np.ndarray       # (M, 4, 4) destination probabilities given leaving (diagonal 0)
    x_mean: np.ndarray   # (D,)
    x_sd: np.ndarray     # (D,)

    def transition(self, m: int, x: np.ndarray) -> np.ndarray:
        """P_ij(x) for draw m:  P_ii = 1 - leave_i,  P_ij = leave_i * pi_ij."""
        xs = (x - self.x_mean) / self.x_sd
        leave = expit(self.a[m] + self.b[m] @ xs)
        P = self.pi[m] * leave[:, None]
        P[np.diag_indices(4)] = 1 - leave
        return P


def fit_cycle_model(e: pd.DataFrame, x: pd.DataFrame, phase: pd.Series, seed: int = 20261202,
                    n_iter: int = 2000, burn: int = 500, thin: int = 5,
                    fixed_rho: Sequence[float] | None = None) -> CycleParams:
    """e, x: monthly frames on the same index; phase: labels (strings) on training months only."""
    rng = np.random.default_rng(seed)
    idx = e.dropna().index.intersection(x.dropna().index).intersection(phase.dropna().index)
    # need consecutive months for the VAR(1) term
    E = e.loc[idx].to_numpy(float)
    S = phase.loc[idx].map({p: i for i, p in enumerate(PHASES)}).to_numpy(int)
    consecutive = np.r_[False, np.diff(idx.to_period("M").astype(int)) == 1]
    t1 = np.flatnonzero(consecutive)                    # months with a previous month available
    X_raw = x.loc[idx].to_numpy(float)
    x_mean, x_sd = X_raw.mean(0), X_raw.std(0)
    X = (X_raw - x_mean) / x_sd
    T, K = E.shape
    D = X.shape[1]

    # initial values
    mu = np.array([E[S == j].mean(0) if (S == j).any() else E.mean(0) for j in range(4)])
    rho = np.full(K, 0.5) if fixed_rho is None else np.where(np.isnan(np.asarray(fixed_rho, float)), 0.5, fixed_rho)
    pooled = np.cov(E.T) + 1e-6 * np.eye(K)
    Sigma = np.array([pooled.copy() for _ in range(4)])
    lam = np.ones(T)
    a = np.full(4, -3.0)
    b = np.zeros((4, D))
    nu0 = K + 12
    keep: Dict[str, List] = {k: [] for k in ("mu", "rho", "Sigma", "a", "b", "pi")}

    # transitions observed (for switch odds and destinations)
    prev, cur = S[t1 - 1], S[t1]
    Xt = X[t1]
    leave_y = (cur != prev).astype(float)

    for it in range(n_iter):
        Phi = np.diag(rho)
        Sinv = np.array([np.linalg.inv(Sigma[j]) for j in range(4)])
        # 1. mu by GLS
        prec = np.eye(4 * K) / 4.0
        rhs = np.zeros(4 * K)
        for t in t1:
            A = np.zeros((K, 4 * K))
            A[:, S[t] * K:(S[t] + 1) * K] += np.eye(K)
            A[:, S[t - 1] * K:(S[t - 1] + 1) * K] -= Phi
            W = lam[t] * Sinv[S[t]]
            w = E[t] - Phi @ E[t - 1]
            prec += A.T @ W @ A
            rhs += A.T @ W @ w
        cov = np.linalg.inv(prec)
        mu = (cov @ rhs + np.linalg.cholesky(cov) @ rng.standard_normal(4 * K)).reshape(4, K)
        # 2. rho by GLS
        prec = np.eye(K) / 0.25
        rhs = np.full(K, 0.5) / 0.25
        for t in t1:
            Dm = np.diag(E[t - 1] - mu[S[t - 1]])
            W = lam[t] * Sinv[S[t]]
            prec += Dm @ W @ Dm
            rhs += Dm @ W @ (E[t] - mu[S[t]])
        cov = np.linalg.inv(prec)
        rho = np.clip(cov @ rhs + np.linalg.cholesky(cov) @ rng.standard_normal(K), -0.99, 0.99)
        if fixed_rho is not None:                      # design variants: hold some rho_k at a set value
            fr = np.asarray(fixed_rho, float)
            rho = np.where(np.isnan(fr), rho, fr)
        Phi = np.diag(rho)
        # residuals
        U = np.zeros((T, K))
        U[t1] = E[t1] - mu[S[t1]] - (E[t1 - 1] - mu[S[t1 - 1]]) @ Phi
        pooled = (U[t1] * lam[t1, None]).T @ U[t1] / len(t1)
        # 3. Sigma_j
        for j in range(4):
            tj = t1[S[t1] == j]
            sc = (nu0 - K - 1) * pooled + (U[tj] * lam[tj, None]).T @ U[tj]
            Sigma[j] = _invwishart(rng, nu0 + len(tj), sc)
        # 4. lambda_t
        for j in range(4):
            tj = t1[S[t1] == j]
            maha = np.einsum("ti,ij,tj->t", U[tj], np.linalg.inv(Sigma[j]), U[tj])
            lam[tj] = rng.gamma((NU + K) / 2.0, 2.0 / (NU + maha))
        # 5. switch odds per origin phase (Polya-Gamma logistic)
        for i in range(4):
            r = prev == i
            Z = np.c_[np.ones(r.sum()), Xt[r]]
            beta = np.r_[a[i], b[i]]
            om = pg1(Z @ beta, rng)
            prior_prec = np.diag(np.r_[1 / 4.0, np.ones(D)])
            prior_mean = np.r_[-3.0, np.zeros(D)]
            P = Z.T @ (Z * om[:, None]) + prior_prec
            Vc = np.linalg.inv(P)
            mc = Vc @ (Z.T @ (leave_y[r] - 0.5) + prior_prec @ prior_mean)
            beta = mc + np.linalg.cholesky(Vc) @ rng.standard_normal(D + 1)
            a[i], b[i] = beta[0], beta[1:]
        if it >= burn and (it - burn) % thin == 0:
            pi = np.zeros((4, 4))
            for i in range(4):
                c = np.array([2.0 if j == NEXT[i] else 0.5 for j in range(4)])
                c[i] = 0.0
                n = np.array([np.sum((prev == i) & (cur == j)) for j in range(4)], float)
                n[i] = 0.0
                alpha_d = (c + n)[np.arange(4) != i]
                pi[i, np.arange(4) != i] = rng.dirichlet(alpha_d)
            keep["mu"].append(mu.copy()); keep["rho"].append(rho.copy()); keep["Sigma"].append(Sigma.copy())
            keep["a"].append(a.copy()); keep["b"].append(b.copy()); keep["pi"].append(pi)
    return CycleParams(*(np.asarray(keep[k]) for k in ("mu", "rho", "Sigma", "a", "b", "pi")), x_mean, x_sd)


def filter_cycle(e: pd.DataFrame, f_var: pd.Series, x: pd.DataFrame, params: CycleParams,
                 decision_month: pd.Timestamp, horizons: Sequence[int] = (0, 1, 3), n_draws: int = 100,
                 start: pd.Timestamp | None = None) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """Phase probabilities for decision_month + h. e, x hold only data known on the decision date.
    Returns ({h: probability vector over PHASES}, filtered probabilities at the last observed month)."""
    e = e.dropna()
    if start is not None:
        e = e[e.index >= start]
    xs = x.reindex(e.index).ffill().fillna(0.0).to_numpy(float)
    E = e.to_numpy(float)
    fv = f_var.reindex(e.index).fillna(0.0).to_numpy(float)
    M = params.mu.shape[0]
    draws = np.linspace(0, M - 1, min(n_draws, M)).round().astype(int)
    last = e.index[-1]
    gap = (decision_month.year - last.year) * 12 + (decision_month.month - last.month)
    x_last = x[x.index <= decision_month].ffill().iloc[-1].fillna(0.0).to_numpy(float)
    outs = {h: [] for h in horizons}
    last_post = []
    for m in draws:
        mu, Phi, Sig = params.mu[m], np.diag(params.rho[m]), params.Sigma[m]
        post = np.full(4, 0.25)
        for t in range(len(E)):
            if t == 0:
                continue
            P = params.transition(m, xs[t])
            ll = np.empty((4, 4))
            for j in range(4):
                cov = Sig[j].copy()
                cov[0, 0] += fv[t]
                means = mu[j] + (E[t - 1] - mu) @ Phi          # (4, K): one mean per previous phase i
                ll[:, j] = _mvt_logpdf(np.broadcast_to(E[t], means.shape), means, cov)
            ll -= ll.max()
            joint = post[:, None] * P * np.exp(ll)
            post = joint.sum(0) / joint.sum()
        last_post.append(post)
        P_last = params.transition(m, x_last)
        cur, done = post, 0
        for h in sorted(horizons):
            while done < gap + h:
                cur = cur @ P_last
                done += 1
            outs[h].append(cur)
    res = {}
    for h in horizons:
        p = np.mean(outs[h], axis=0)
        p = np.maximum(p, PROB_FLOOR)
        res[h] = p / p.sum()
    return res, np.mean(last_post, axis=0)
