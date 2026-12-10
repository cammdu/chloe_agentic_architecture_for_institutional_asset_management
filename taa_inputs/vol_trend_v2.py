"""Volatility + trend TAA, VERSION 2 (Chloe, 4 Dec 2026). New file; v1 (volatility.py) and its results stay as they were.

Design from theory, fixed before any v2 result:
    * every risky asset is managed, not only equities (volatility clusters in bonds and credit too)
    * exposure is scaled continuously by forecast volatility (Moreira & Muir 2017), de-risk only: never above the SAA
    * a trend filter is added (time-series momentum, Moskowitz, Ooi & Pedersen 2012): volatility reacts to turbulence,
      trend to sustained falls, so they protect in different ways
    * whatever is cut goes to cash (T-bills); nothing is levered; the SAA is the default when markets are calm

At the end of month t, for each risky asset i (x = monthly excess return over cash):
    sigma_i,t   = sqrt(12 * mean(x_i,s^2, s = t-5..t))                  6-month realised volatility (monthly data:
                                                                         no free daily data exist for every asset)
    sigma*_i,t  = expanding median of sigma_i over months <= t (needs 60 months)          "normal" volatility
    v_i         = min(1, sigma*_i,t / sigma_i,t)                       continuous volatility scale, 1 when calm
    TSMOM_i     = sum_{k=1..12} ln(1 + x_i,t-k)                         12-month trend, skipping month t (as in
                                                                         relative_signals.py: yields are monthly averages)
    g_i         = 0.5 if TSMOM_i < 0 else 1                            trend halves the position in a downtrend
    tilt_i      = -min(m, w_saa_i * (1 - v_i * g_i))                    m = IPS max tilt per asset
    cash tilt   = -sum_i tilt_i
Then the usual IPS steps: tracking-error limit (36-month risk model incl. cash, shrink 50% to diagonal),
no-trade band, turnover cap, costs per asset class.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

VOL_MONTHS = 6
NORMAL_MIN_MONTHS = 60
TREND_MONTHS = 12
TREND_CUT = 0.5


def load_config(path=Path(__file__).with_name("config_v2.json")) -> dict:
    return json.loads(Path(path).read_text())


def vol(x: pd.DataFrame) -> pd.DataFrame:
    return np.sqrt(12 * np.square(x).rolling(VOL_MONTHS, min_periods=VOL_MONTHS).mean())


def normal(sig: pd.DataFrame) -> pd.DataFrame:
    return sig.expanding(NORMAL_MIN_MONTHS).median()


def trend(x: pd.DataFrame) -> pd.DataFrame:
    return np.log1p(x).shift(1).rolling(TREND_MONTHS, min_periods=TREND_MONTHS).sum()


def scales(sig, star, tsm) -> np.ndarray:
    v = np.where(np.isfinite(sig) & np.isfinite(star) & (sig > 0), np.minimum(1.0, star / np.where(sig > 0, sig, 1)), 1.0)
    g = np.where(np.isfinite(tsm) & (tsm < 0), TREND_CUT, 1.0)
    return v * g


def decide(w_now, w_saa, scale, Sigma, costs, cfg) -> dict:
    """w = (risky assets..., cash). scale has one entry per risky asset; cash is the last element."""
    rb = cfg["risk_budget"]; m = rb["max_tilt_per_asset"]["value"]
    risky = w_saa[:-1]
    a = -np.minimum(m, risky * (1 - scale))
    a = np.r_[a, -a.sum()]
    te = float(np.sqrt(max(12 * a @ Sigma @ a, 0.0)))
    te_max = rb["tracking_error_limit_annual"]["value"]
    reasons = []
    if a[-1] > 1e-12:
        reasons.append("volatility above normal and/or downtrend: part moved to cash")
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
    if not reasons:
        reasons = ["calm and trending up: hold the SAA"]
    return {"target": target, "trade": trade, "new_holdings": w_now + trade, "tracking_error": te,
            "cost": float(costs @ np.abs(trade)), "reasons": reasons}


# Fast + slow trend blend (pre-registered 8 Dec 2026, scripts/taa_trend_blend_test.py). Additive; nothing above changes.
FAST_MONTHS = 3


def trend_n(x: pd.DataFrame, months: int) -> pd.DataFrame:
    """Same as trend() with another lookback: sum of ln(1+x) over months t-months..t-1 (skips month t)."""
    return np.log1p(x).shift(1).rolling(months, min_periods=months).sum()


def scales_blend(tsm_slow, tsm_fast) -> np.ndarray:
    """1 - 0.25 per negative signal: both down = 0.5 (the same deepest cut as scales()), one down = 0.75."""
    neg = lambda a: np.isfinite(a) & (a < 0)
    return 1.0 - 0.25 * neg(tsm_slow) - 0.25 * neg(tsm_fast)
