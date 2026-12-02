"""Scores and guardrails (design doc, "Calibration and scoring" and "Validation plan").

Primary score (pre-registered 2 Dec 2026):
    LogLoss_h = -(1/T) sum_t ln p_t(y_{t+h})                         natural log, p floored at 0.002
    Score     = 0.2 LogLoss_0 + 0.5 LogLoss_1 + 0.3 LogLoss_3
    Skill     = 1 - Score_model / Score_climatology

Guardrails:
    Brier_h   = (1/T) sum_t sum_k (p_t(k) - 1{y = k})^2              multiclass
    ECE       = sum_bins (n_b / T) |mean predicted p - observed frequency|,  10 equal-width bins,
                computed one-vs-rest per class and reported per class
    false rule-out rate = share of months with p_t(y_t) < 0.05
    regime changes per year = 12 * (number of months whose argmax differs from the previous month) / T

Diebold-Mariano test on loss differences d_t = L_model,t - L_bench,t:
    DM = mean(d) / sqrt(LRV / T),   LRV = gamma_0 + 2 sum_{k=1}^{L} (1 - k/(L+1)) gamma_k   (Newey-West)
    L  = max(h, floor(4 (T/100)^(2/9)))   (at least h lags, since h-step forecasts overlap)
    p-value two-sided from N(0, 1).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import norm

WEIGHTS = {0: 0.2, 1: 0.5, 3: 0.3}


def log_loss(p_true: np.ndarray) -> float:
    return float(-np.mean(np.log(np.maximum(p_true, 0.002))))


def weighted_score(per_h: Dict[int, float]) -> float:
    return float(sum(WEIGHTS[h] * per_h[h] for h in WEIGHTS))


def brier(P: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def ece_one_vs_rest(p: np.ndarray, hit: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    tot = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            tot += m.mean() * abs(p[m].mean() - hit[m].mean())
    return float(tot)


def changes_per_year(P: np.ndarray) -> float:
    top = P.argmax(1)
    return float(12.0 * np.sum(top[1:] != top[:-1]) / len(top))


def diebold_mariano(loss_model: np.ndarray, loss_bench: np.ndarray, h: int = 0) -> Dict[str, float]:
    d = np.asarray(loss_model) - np.asarray(loss_bench)
    d = d[~np.isnan(d)]
    T = len(d)
    L = max(h, int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0))))
    dc = d - d.mean()
    lrv = dc @ dc / T
    for k in range(1, L + 1):
        lrv += 2 * (1 - k / (L + 1)) * (dc[k:] @ dc[:-k]) / T
    stat = d.mean() / np.sqrt(lrv / T)
    return {"mean_diff": float(d.mean()), "dm": float(stat), "p_value": float(2 * norm.sf(abs(stat))), "lags": L}
