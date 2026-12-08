"""Monthly TAA decision step for many assets with relative signals (Chloe, 4 Dec 2026).

Same governance as decision.py (SAA anchor, IPS risk budget, costs, no-trade band; default is NO deviation), but the
tilt comes from the within-class composite of relative_signals.py, so each class keeps its SAA weight.

Inputs per month: SAA weights w_saa (0 for assets not yet investable), holdings w_now, composite scores c (NaN = no
view), asset class of each asset, covariance Sigma, IPS values (config_multi.json), costs per asset.

Steps:
    1. raw tilt        a_i = conf * m * clip(c_i / 2, -1, 1)          m = max tilt per asset; c = 2 gives the full m
                       (a_i = 0 where c_i is NaN or the asset is not investable)
    2. long-only       a_i = max(a_i, -w_saa_i)
       class-neutral   inside each class, if sum(a) > 0 scale the positive tilts down, if < 0 scale the negative
                       tilts down, so every class sums to exactly 0 (class weights stay at the SAA)
    3. risk budget     TE = sqrt(12 a' Sigma a); if TE > TE_max: a = a * TE_max / TE
    4. target          w_saa + a
    5. no-trade band   if max_i |target_i - w_now_i| < b: keep w_now
    6. turnover cap    trade = target - w_now; if sum|trade| / 2 > u: trade = trade * u / (sum|trade| / 2)
    7. cost            sum_i cost_i |trade_i|
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_config(path=Path(__file__).with_name("config_multi.json")) -> dict:
    return json.loads(Path(path).read_text())


def class_neutral(a: np.ndarray, classes: list) -> np.ndarray:
    a = a.copy()
    for cls in set(classes):
        idx = np.array([c == cls for c in classes])
        s = a[idx].sum()
        if abs(s) < 1e-15:
            continue
        sub = a[idx]
        pos, neg = sub[sub > 0].sum(), -sub[sub < 0].sum()
        if s > 0:
            sub[sub > 0] *= neg / pos if pos > 0 else 0.0
        else:
            sub[sub < 0] *= pos / neg if neg > 0 else 0.0
        a[idx] = sub
    return a


def decide(w_now, w_saa, c, classes, Sigma, costs, cfg, confidence=1.0) -> dict:
    rb = cfg["risk_budget"]; m = rb["max_tilt_per_asset"]["value"]
    c = np.where(np.isfinite(c) & (w_saa > 0), c, 0.0)
    a = confidence * m * np.clip(c / 2, -1, 1)
    a = np.maximum(a, -w_saa)
    a = class_neutral(a, classes)
    te = float(np.sqrt(max(12 * a @ Sigma @ a, 0.0)))
    te_max = rb["tracking_error_limit_annual"]["value"]
    reasons = []
    if te > te_max:
        a *= te_max / te; te = te_max; reasons.append(f"tilt scaled to the {te_max:.0%} tracking-error limit")
    target = w_saa + a
    if np.max(np.abs(target - w_now)) < cfg["no_trade_band"]["value"]:
        trade = np.zeros_like(w_now); reasons.append("inside the no-trade band: hold")
    else:
        trade = target - w_now
        u = rb["turnover_cap_monthly_one_way"]["value"]; turn = np.abs(trade).sum() / 2
        if turn > u:
            trade = trade * u / turn; reasons.append("trade cut to the turnover cap")
    return {"target": target, "trade": trade, "new_holdings": w_now + trade, "active": w_now + trade - w_saa,
            "tracking_error": te, "cost": float(costs @ np.abs(trade)), "reasons": reasons}
