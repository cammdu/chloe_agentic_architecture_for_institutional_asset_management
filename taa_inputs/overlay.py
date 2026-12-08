"""TAA overlay v1. Rules fixed and committed before any result of this combination was computed.

Universe: US stocks (CRSP value-weighted, Fama/French file), 10-year Treasuries (priced from DGS10), T-bills (RF).
Policy portfolio: 60% stocks / 40% bonds, bonds held as 10-year Treasuries.

Input 1, equity trend (known at month end d; chosen on 1973-2014 in the fall-model test, where it beat the rest):
    trend_d = TR_d / mean(TR_{d-9..d}) - 1;   w_eq = 0.60 if trend_d >= 0 else 0.30
Input 2, duration (Treasury next-quarter excess-return forecast; out-of-sample R^2 +2.7%, Clark-West p = 0.004
on 1973-2014 in the return-model test; same model, regime_model/return_model.py, six market features):
    f_d = forecast of 3-month 10-year Treasury excess return;  m_d = its historical-mean forecast
    bond sleeve (1 - w_eq):  all in 10-year Treasuries if f_d >= m_d, else half 10-year, half T-bills
Channel from the regime picker (the only one):
    if P_picker(Recession next month) >= 0.50 then w_eq = min(w_eq, 0.30)
    P_picker = real-time ensemble (cycle_provisional.json), available from 1992.
Portfolio return for month d+1: w_eq r_eq + (1 - w_eq) [s r_10y + (1 - s) r_bill],  s = share of the sleeve in 10y;
cost 10bp per unit of weight traded in each of the three holdings.

Pre-registered rules:
    Overlay (inputs 1 + 2) passes on 2015-01 to 2024-11 (scored once, only after Chloe's go-ahead) if its Sharpe
    ratio is at least that of static 60/40 AND its maximum drawdown is smaller.
    The channel is kept only if, on 1992-2014, overlay + channel has a Sharpe ratio no lower and a maximum
    drawdown no deeper than the overlay alone, with at least one strictly better.
1973-2014 results are reported for context only: both inputs were picked on that period, so they are in-sample.
"""
from __future__ import annotations

import numpy as np

W_ON, W_OFF = 0.60, 0.30
COST = 0.001
RECESSION_CAP_AT = 0.50


def equity_weight(trend: np.ndarray) -> np.ndarray:
    return np.where(trend >= 0, W_ON, W_OFF)


def long_share(f_tsy: np.ndarray, f_mean: np.ndarray) -> np.ndarray:
    return np.where(f_tsy >= f_mean, 1.0, 0.5)


def regime_channel(w_eq: np.ndarray, p_recession: np.ndarray) -> np.ndarray:
    return np.where(p_recession >= RECESSION_CAP_AT, np.minimum(w_eq, W_OFF), w_eq)


def backtest(w_eq, s, r_eq, r_10y, r_bill) -> dict:
    H = np.column_stack([w_eq, (1 - w_eq) * s, (1 - w_eq) * (1 - s)])
    Hp = np.vstack([[0.6, 0.4, 0.0], H[:-1]])
    r = H[:, 0] * r_eq + H[:, 1] * r_10y + H[:, 2] * r_bill - COST * np.abs(H - Hp).sum(1)
    xs = r - r_bill
    wealth = np.cumprod(1 + r)
    return {"ann return": float(wealth[-1] ** (12 / len(r)) - 1), "ann vol": float(np.std(r) * np.sqrt(12)),
            "sharpe": float(xs.mean() / xs.std() * np.sqrt(12)),
            "max drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
            "turnover per year": float(np.abs(H - Hp).sum() * 12 / len(r) / 2),
            "mean equity weight": float(H[:, 0].mean())}
