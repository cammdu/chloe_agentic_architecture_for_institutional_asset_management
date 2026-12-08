"""Volatility-managed TAA step (Chloe, 4 Dec 2026): de-risk equities when forecast volatility is high, sit at the SAA
when it is normal or calm. Rules written and committed before any result was computed.

Evidence behind it (not tuned here): volatility clusters, so last month's realised volatility forecasts next month's;
returns do not rise enough with volatility to compensate (Moreira & Muir 2017, "Volatility-Managed Portfolios").

Inputs at the end of month t:
    daily equity excess returns r_d in month t (Ken French daily files)
    realised volatility   sigma_t = sqrt(252 * mean_{d in month t} r_d^2)                     annualised
    normal volatility     sigma*_t = median of sigma_s over all months s <= t with at least 60 months of history
                          (expanding, so it only uses data known at t)
Equity tilt (de-risk only; money goes to T-bills; bonds stay at the SAA):
    a_eq = -min(m, w_saa_eq * (1 - sigma*_t / sigma_t))   if sigma_t > sigma*_t,   else 0
    which is the Moreira-Muir scaling w_eq = w_saa_eq * sigma* / sigma, capped at the IPS max tilt m and never levered up.
Then the same IPS steps as the 2-asset step (decision.py): TE limit (36-month risk model, 50% shrink to diagonal),
no-trade band, turnover cap, costs. Assets (equity, bonds, T-bills); the full portfolio stays invested.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_MONTHS = 60


def realised_vol(daily_xs: pd.Series) -> pd.Series:
    g = daily_xs.groupby(daily_xs.index.to_period("M"))
    v = np.sqrt(252 * g.apply(lambda x: float(np.mean(np.square(x)))))
    v.index = v.index.to_timestamp("M")
    return v


MONTHLY_WINDOW = 6


def realised_vol_monthly(monthly_xs: pd.Series) -> pd.Series:
    """Substitute when no daily data exist (emerging markets; fixed 4 Dec 2026 before that test ran):
    sigma_t = sqrt(12 * mean of squared monthly excess returns over months t-5..t). Noisier and slower than the daily
    estimate, so it reacts later to a volatility spike."""
    return np.sqrt(12 * np.square(monthly_xs).rolling(MONTHLY_WINDOW, min_periods=MONTHLY_WINDOW).mean())


def normal_vol(sig: pd.Series) -> pd.Series:
    return sig.expanding(MIN_MONTHS).median()


def equity_tilt(sigma: float, sigma_star: float, w_eq: float, m: float) -> float:
    if not (np.isfinite(sigma) and np.isfinite(sigma_star)) or sigma <= sigma_star:
        return 0.0
    return -min(m, w_eq * (1 - sigma_star / sigma))


def decide(w_now, w_saa, a_eq, Sigma, cfg, costs) -> dict:
    """w = (equity, bonds, tbills). a_eq <= 0 moves equity into T-bills."""
    rb = cfg["risk_budget"]
    a = np.array([a_eq, 0.0, -a_eq])
    te = float(np.sqrt(max(12 * a @ Sigma @ a, 0.0)))
    te_max = rb["tracking_error_limit_annual"]["value"]
    reasons = ["equity volatility above normal: de-risk into T-bills"] if a_eq < 0 else []
    if te > te_max:
        a *= te_max / te; te = te_max; reasons.append(f"tilt scaled to the {te_max:.0%} tracking-error limit")
    target = w_saa + a
    if np.max(np.abs(target - w_now)) < cfg["no_trade_band"]["value"]:
        trade = np.zeros(3); reasons.append("inside the no-trade band: hold")
    else:
        trade = target - w_now
        u = rb["turnover_cap_monthly_one_way"]["value"]; turn = np.abs(trade).sum() / 2
        if turn > u:
            trade = trade * u / turn; reasons.append("trade cut to the turnover cap")
    if not reasons:
        reasons = ["volatility normal: hold the SAA"]
    return {"target": target, "trade": trade, "new_holdings": w_now + trade, "tracking_error": te,
            "cost": float(costs @ np.abs(trade)), "reasons": reasons}
