"""Exact Polya-Gamma PG(1, c) draws, vectorised (Polson, Scott and Windle 2013; Windle 2013, Ch. 2).

Why: with the augmentation omega ~ PG(1, psi), the logistic likelihood becomes Gaussian in psi:

    (e^psi)^y / (1 + e^psi) = 2^-1 * e^(kappa*psi) * E_omega[ exp(-omega * psi^2 / 2) ],   kappa = y - 1/2

so every regression coefficient of a logistic model has a Normal full conditional and the whole
hierarchical model can be sampled by exact Gibbs steps (no tuning, fully reproducible from a seed).

Algorithm (J*(1, z) by Devroye's alternating-series method, then PG(1, c) = J*(1, |c|/2) / 4):

    t  = 0.64,   K = pi^2/8 + z^2/2
    p  = (pi / (2K)) * exp(-K t)                       weight of the right piece   (x > t)
    q  = 2 exp(-z) * IGcdf(t; mu = 1/z, lambda = 1)    weight of the left piece    (x < t)
    propose  X = t + E/K, E ~ Exp(1)                   with probability p/(p+q)
             X ~ InverseGaussian(1/z, 1) truncated to (0, t)   otherwise
    accept by the alternating series  S_n(X) = sum_{k<=n} (-1)^k a_k(X):
        a_k(x) = pi (k+1/2) (2/(pi x))^(3/2) exp(-2 (k+1/2)^2 / x)   for x <= t
        a_k(x) = pi (k+1/2) exp(-(k+1/2)^2 pi^2 x / 2)               for x >  t
    draw U*a_0(X); accept as soon as it falls below an odd partial sum, reject once above an even one.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

_T = 0.64


def _a(n: int, x: np.ndarray) -> np.ndarray:
    k = n + 0.5
    left = np.pi * k * (2.0 / (np.pi * x)) ** 1.5 * np.exp(-2.0 * k * k / x)
    right = np.pi * k * np.exp(-k * k * np.pi ** 2 * x / 2.0)
    return np.where(x <= _T, left, right)


def _ig_cdf(t: float, mu: np.ndarray) -> np.ndarray:
    """Inverse Gaussian(mu, lambda=1) CDF at t:
       Phi(sqrt(1/t) (t/mu - 1)) + exp(2/mu) Phi(-sqrt(1/t) (t/mu + 1))."""
    r = np.sqrt(1.0 / t)
    return ndtr(r * (t / mu - 1.0)) + np.exp(2.0 / mu) * ndtr(-r * (t / mu + 1.0))


def _truncated_ig(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """InverseGaussian(1/z, 1) restricted to (0, t)."""
    out = np.empty_like(z)
    mu = 1.0 / z
    big = mu > _T
    # mu > t: X = t / (1 + t E1)^2 with E1^2 <= 2 E2 / t, accepted with probability exp(-z^2 X / 2)
    idx = np.flatnonzero(big)
    while idx.size:
        e1 = rng.exponential(size=idx.size)
        e2 = rng.exponential(size=idx.size)
        ok = e1 * e1 <= 2.0 * e2 / _T
        x = _T / (1.0 + _T * e1) ** 2
        ok &= rng.uniform(size=idx.size) <= np.exp(-0.5 * z[idx] ** 2 * x)
        out[idx[ok]] = x[ok]
        idx = idx[~ok]
    # mu <= t: standard IG draw (Michael, Schucany and Haas 1976), redrawn until below t
    idx = np.flatnonzero(~big)
    while idx.size:
        m = mu[idx]
        y = rng.standard_normal(idx.size) ** 2
        x = m + 0.5 * m * m * y - 0.5 * m * np.sqrt(4.0 * m * y + (m * y) ** 2)
        flip = rng.uniform(size=idx.size) > m / (m + x)
        x = np.where(flip, m * m / x, x)
        ok = x < _T
        out[idx[ok]] = x[ok]
        idx = idx[~ok]
    return out


def pg1(c: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One PG(1, c_i) draw per element of c."""
    c = np.asarray(c, dtype=float)
    z = np.maximum(np.abs(c) * 0.5, 1e-8)
    out = np.empty_like(z)
    K = np.pi ** 2 / 8.0 + z * z / 2.0
    p = np.pi / (2.0 * K) * np.exp(-K * _T)
    q = 2.0 * np.exp(-z) * _ig_cdf(_T, 1.0 / z)
    idx = np.arange(z.size)
    while idx.size:
        zi, Ki = z[idx], K[idx]
        right = rng.uniform(size=idx.size) < p[idx] / (p[idx] + q[idx])
        x = np.empty(idx.size)
        x[right] = _T + rng.exponential(size=right.sum()) / Ki[right]
        if (~right).any():
            x[~right] = _truncated_ig(zi[~right], rng)
        s = _a(0, x)
        y = rng.uniform(size=idx.size) * s
        decided = np.zeros(idx.size, dtype=bool)
        accepted = np.zeros(idx.size, dtype=bool)
        n = 0
        while not decided.all():
            n += 1
            und = ~decided
            if n % 2 == 1:
                s[und] -= _a(n, x[und])
                acc = und & (y <= s)
                accepted |= acc
                decided |= acc
            else:
                s[und] += _a(n, x[und])
                decided |= und & (y > s)
            if n > 200:          # never reached in practice; guards against an infinite loop
                decided[:] = True
        out[idx[accepted]] = 0.25 * x[accepted]
        idx = idx[~accepted]
    return out
