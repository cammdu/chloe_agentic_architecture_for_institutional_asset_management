"""Currency carry + time-series momentum (Chloe, 8 Dec 2026). Pre-registered; frozen with config_fx.json.

Why: the relative TAA test on six markets (taa_multi_intl.json) had only equities and government bonds. Carry and
momentum are usually reported strongest in currencies, so this is a fresh asset class, not a re-test of the same data.
Definitions are textbook defaults, fixed before any FX data was downloaded: Lustig-Verdelhan style rate-differential
carry (Koijen, Moskowitz, Pedersen & Vrugt 2018, "Carry") and 12-month time-series momentum (Moskowitz, Ooi &
Pedersen 2012). Nothing below is tuned.

Data (FRED, free, no API key; data/regime_model/market/<id>.csv with columns date,value):
    spot  H.10 daily noon rates, month-end = last daily value in the month, converted to USD per unit of currency
          EUR: DEXUSEU from Jan 1999 only (FRED no longer serves the DEM series DEXGEUS)
    rates OECD 3-month interbank rates, monthly averages, % a year (JPY: call rate; USD: IR3TIB01USM156N)

Return of a long position in currency i, funded in USD, decision at month end t, earned over month t+1:
    x_{i,t+1} = (S_{i,t+1} / S_{i,t}) * (1 + r_{i,t} / 12) - (1 + r_{us,t} / 12)
(the forward premium approximated by the rate gap, i.e. covered interest parity).

Signals at month end t (data through month t only; spot is a month-end value, so no averaging overlap):
    CARRY_i = r_{i,t} - r_{us,t}
    MOM_i   = sum_{k=0..11} ln(1 + x_{i,t-k})
    a one-month gap in a rate series is carried forward from the month before (US Apr 2020 is missing)
Investable at t: S at t and t+1, r_i and r_us at t, 12 months of x for MOM, and at least 24 months of x for the
covariance (risk_model.min_months), so a new currency enters only once it can be risk-modelled.

Weights:
    carry sleeve     rank CARRY across investable currencies (1 = lowest); w_i = rank_i - mean(rank): long high-rate,
                     short low-rate currencies, zero net exposure to the dollar
    momentum sleeve  w_i = sign(MOM_i) / N  (net long or short the dollar is allowed)
    each sleeve is scaled to 5% ex-ante annual volatility with a 36-month covariance of x (at least 24 months),
    shrunk halfway to its diagonal; gross leverage (sum |w|) capped at 3
    combined         w = 0.5 * carry + 0.5 * momentum
Net return month t+1: w_t . x_{t+1} - 5bp * sum_i |w_{i,t} - w_{i,t-1}| (previous month's weights, 0 if not held).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "data" / "regime_model" / "market"
CFG = Path(__file__).with_name("config_fx.json")


def load_config():
    return json.loads(CFG.read_text())


def _series(sid):
    s = pd.read_csv(M / f"{sid}.csv", na_values=".", parse_dates=["date"]).dropna().set_index("date")["value"]
    return s.astype(float)


def _usd_per_fx(sid, quote):
    s = _series(sid).resample("ME").last().dropna()
    return s if quote == "usd_per_fx" else 1.0 / s


def _rate(sid, fill=1):
    return (_series(sid) / 100).resample("ME").mean().ffill(limit=fill).dropna()


def load(cfg=None):
    """Monthly spot (USD per unit) and rates (decimal a year) per currency, plus the USD rate."""
    cfg = cfg or load_config()
    S, R = {}, {}
    for c, d in cfg["currencies"].items():
        s = _usd_per_fx(d["spot"], d["quote"])
        S[c] = s
        fill = cfg.get("rate_gap_fill_months", 1)
        r = _rate(d["rate"], fill)
        if "rate_fallback" in d and (M / f"{d['rate_fallback']}.csv").exists():
            r = r.combine_first(_rate(d["rate_fallback"], fill))
        R[c] = r
    return pd.DataFrame(S).sort_index(), pd.DataFrame(R).sort_index(), _rate(cfg["usd_rate"], cfg.get("rate_gap_fill_months", 1))


def excess_returns(S, R, r_us):
    """x at month t+1 is stored at row t+1."""
    idx = S.index
    R, r_us = R.reindex(idx), r_us.reindex(idx)
    return (S / S.shift(1)) * (1 + R.shift(1) / 12) - (1 + r_us.shift(1).to_numpy()[:, None] / 12)


def signals(x, R, r_us, months=12):
    carry = R.reindex(x.index).sub(r_us.reindex(x.index), axis=0)
    mom = np.log1p(x).rolling(months, min_periods=months).sum()
    return carry, mom


def carry_weights(c):
    r = c.rank()
    return r - r.mean()


def momentum_weights(m):
    return np.sign(m) / len(m)


def cov(x_hist, cfg):
    rm = cfg["risk_model"]
    h = x_hist.tail(rm["window_months"])
    if len(h) < rm["min_months"]:
        return None
    S = h.cov(min_periods=rm["min_months"]).to_numpy()
    if not np.isfinite(S).all():
        return None
    return (1 - rm["shrink_to_diagonal"]) * S + rm["shrink_to_diagonal"] * np.diag(np.diag(S))


def scale(w, Sigma, cfg):
    v = float(np.sqrt(max(w @ Sigma @ w, 0.0)) * np.sqrt(12))
    if v <= 0:
        return w * 0.0
    w = w * cfg["vol_target_annual"] / v
    g = np.abs(w).sum()
    return w * (cfg["max_gross_leverage"] / g) if g > cfg["max_gross_leverage"] else w


def weights_at(x, carry, mom, cfg, t, nxt=None, sleeves=("carry", "momentum")):
    """Weights decided at month end t (None if fewer than min_currencies are investable). nxt: the month the return is
    earned; when given, a currency also needs its return there (backtest). Live use passes nxt=None."""
    sw = cfg["sleeve_weights"]
    hist = x.loc[:t].tail(cfg["risk_model"]["window_months"]).notna().sum()
    inv = [c for c in x.columns if np.isfinite(carry.at[t, c]) and np.isfinite(mom.at[t, c])
           and (nxt is None or np.isfinite(x.at[nxt, c])) and hist[c] >= cfg["risk_model"]["min_months"]]
    if len(inv) < cfg["min_currencies"]:
        return None, inv
    Sigma = cov(x.loc[:t, inv], cfg)
    if Sigma is None:
        return None, inv
    w = pd.Series(0.0, index=x.columns)
    tot = sum(sw[s] for s in sleeves)
    if "carry" in sleeves:
        w[inv] += sw["carry"] / tot * scale(carry_weights(carry.loc[t, inv]).to_numpy(), Sigma, cfg)
    if "momentum" in sleeves:
        w[inv] += sw["momentum"] / tot * scale(momentum_weights(mom.loc[t, inv]).to_numpy(), Sigma, cfg)
    return w, inv


def backtest(x, carry, mom, cfg, sleeves=("carry", "momentum")):
    """Monthly net returns of the strategy, indexed by the month the return is earned."""
    last = pd.Timestamp(cfg["window"]["last"])
    cost = cfg["costs_bp_per_unit_traded"]["value"] / 1e4
    prev = pd.Series(0.0, index=x.columns)
    rows, started = [], False
    for i, t in enumerate(x.index[:-1]):
        if t > last:
            break
        nxt = x.index[i + 1]
        w, inv = weights_at(x, carry, mom, cfg, t, nxt, sleeves)
        if w is None:
            if started and len(inv) < cfg["min_currencies"]:
                prev[:] = 0.0
            continue
        started = True
        tc = cost * float(np.abs(w - prev).sum())
        r = float(w[inv] @ x.loc[nxt, inv]) - tc
        rows.append({"date": nxt, "ret": r, "cost": tc, "gross_leverage": float(np.abs(w).sum()),
                     "net_usd": float(w.sum()), "n": len(inv)})
        prev = w
    return pd.DataFrame(rows).set_index("date")
