"""Monthly TAA decision step: should the portfolio deviate from the SAA, and by how much? (Chloe, 4 Dec 2026)

Default is NO deviation: the target equals the SAA unless signals ask for a tilt, and no trade happens unless a
holding is outside the no-trade band. Inputs (taa_inputs/config.json lists sources; PLACEHOLDER values await the IPS):
    SAA weights w_saa, current holdings w_now
    tactical signals, separate from the regime picker:
        equity_trend   s_eq  = -1 if price < 10-month average at the last review date else 0   (de-risk only, as tested)
        bond_duration  s_dur = clip(z / 2, -1, 1),  z = (12-month Treasury excess forecast - historical mean forecast)
                               / sd of that difference over past forecasts (expanding)
    confidence c_k per signal (from the tests)
    risk model: Sigma = 0.5 S_36 + 0.5 diag(S_36), S_36 = sample covariance of the last 36 monthly returns
    risk budget: tracking-error limit TE_max, max tilt per asset m, monthly turnover cap u
    trading costs per asset, no-trade band b
    optional regime channel (off by default): if P(Recession) >= 0.5, equity tilt <= 0

Steps:
    1. raw active weights  a_eq = c_eq m s_eq,  offset by 10y Treasuries
                           a_dur = c_dur m s_dur in 10y Treasuries, offset by T-bills
       a = (a_eq, -a_eq + a_dur, -a_dur)     sums to zero, so the portfolio stays fully invested
    2. per-asset cap: a_i = clip(a_i, -m, m);  long-only: w_saa + a >= 0
    3. risk budget: TE = sqrt(12 a' Sigma a); if TE > TE_max then a = a * TE_max / TE
    4. target = w_saa + a
    5. no-trade band: if max_i |target_i - w_now_i| < b, keep w_now (no trade)
    6. turnover cap: trade = target - w_now; if sum|trade| / 2 > u, scale trade by u / (sum|trade| / 2)
    7. cost = sum_i cost_i |trade_i|
Output per month: target, trade, active weights, TE, which signals fired, and why (a plain-text reason).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ASSETS = ("equity", "treasury_10y", "tbills")


def load_config(path=Path(__file__).with_name("config.json")) -> dict:
    return json.loads(Path(path).read_text())


def risk_model(R: np.ndarray, shrink: float) -> np.ndarray:
    S = np.cov(R, rowvar=False)
    return (1 - shrink) * S + shrink * np.diag(np.diag(S))


def decide(w_now, w_saa, s_eq, s_dur, Sigma, cfg, p_recession=None) -> dict:
    rb = cfg["risk_budget"]; m = rb["max_tilt_per_asset"]["value"]
    c_eq, c_dur = cfg["signals"]["equity_trend"]["confidence"], cfg["signals"]["bond_duration"]["confidence"]
    a_eq, a_dur = c_eq * m * s_eq, c_dur * m * s_dur
    ch = cfg["regime_channel"]
    reasons = []
    if ch["enabled"] and p_recession is not None and p_recession >= ch["cap_equity_tilt_if_p_recession_at_least"]:
        a_eq = min(a_eq, 0.0); reasons.append("regime channel: recession risk caps equity tilt at 0")
    a = np.array([a_eq, -a_eq + a_dur, -a_dur])
    a = np.clip(a, -m, m)
    a = np.maximum(a, -w_saa)                             # long-only
    a[2] = -a[0] - a[1]                                   # keep it fully invested after clipping
    te = float(np.sqrt(12 * a @ Sigma @ a))
    te_max = rb["tracking_error_limit_annual"]["value"]
    if te > te_max:
        a *= te_max / te; reasons.append(f"tilt scaled to the {te_max:.0%} tracking-error limit"); te = te_max
    target = w_saa + a
    band = cfg["no_trade_band"]["value"]
    if np.max(np.abs(target - w_now)) < band:
        trade = np.zeros(3); reasons.append("inside the no-trade band: hold")
    else:
        trade = target - w_now
        u = rb["turnover_cap_monthly_one_way"]["value"]; turn = np.abs(trade).sum() / 2
        if turn > u:
            trade *= u / turn; reasons.append("trade cut to the turnover cap")
    costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][k] for k in ASSETS]) / 1e4
    if s_eq < 0: reasons.insert(0, "equity trend negative: de-risk")
    if s_dur != 0: reasons.insert(0, f"bond forecast {'above' if s_dur > 0 else 'below'} average: {'longer' if s_dur > 0 else 'shorter'} duration")
    if not reasons: reasons = ["no signal: hold the SAA"]
    return {"target": target.tolist(), "trade": trade.tolist(), "new_holdings": (w_now + trade).tolist(),
            "active_vs_saa": (w_now + trade - w_saa).tolist(), "tracking_error": te,
            "cost": float(costs @ np.abs(trade)), "reasons": reasons}
