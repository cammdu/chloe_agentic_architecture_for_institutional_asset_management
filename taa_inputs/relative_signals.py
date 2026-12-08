"""Relative (cross-sectional) TAA signals: momentum, value and carry, compared WITHIN each asset class (Chloe, 4 Dec 2026).

Why within class: the one stock-versus-bond timing bet already failed its clean test (taa_decision_2015_2024.json). These
signals make many small relative bets instead (which country's equities, which country's or maturity's bonds), so every
class keeps its SAA weight and only the mix inside it moves. Definitions are textbook defaults, fixed before any test,
not tuned: Asness, Moskowitz & Pedersen (2013) "Value and Momentum Everywhere"; Koijen, Moskowitz, Pedersen & Vrugt
(2018) "Carry".

Timing. A decision is made at the end of month t and earns month t+1. Every signal uses data through month t-1 only
(a one-month skip for every asset). The skip matters because several yields are monthly AVERAGES: the return of month
t+1 then shares part of month t's daily moves, which would make a signal that includes month t look falsely good.

Inputs are monthly DataFrames, rows = month ends, columns = assets.
    x      excess return of each asset over cash (for equities: USD return minus US T-bill; bonds: local return minus
           local short rate, i.e. currency-hedged)
    level  the yield or yield spread that defines value and carry for rate assets (NaN for equities)
    carry  the carry measure (yield minus short rate for bonds; trailing 12-month dividend yield for equities)

Signal formulas at decision month t (k = months back):
    MOM_i   = sum_{k=1..12} ln(1 + x_{i,t-k})                         12 months of return, skipping month t
    VAL_i   = equities:  -sum_{k=13..60} ln(1 + x_{i,t-k})            5-year reversal, excluding the momentum year
              rate assets: level_{i,t-1} - level_{i,t-61}             yield up over 5 years = cheaper
    CARRY_i = carry_{i,t-1}
Within each class and date, each signal is turned into a cross-sectional z-score over the assets that have it:
    z_i = (S_i - mean_j S_j) / sd_j S_j     (needs at least 2 assets; 0 if the spread is 0)
Composite c_i = mean of the z-scores the asset has (equal weights; no signal is favoured before testing), then
re-centred so it sums to zero inside the class.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MOM_MONTHS = 12
VALUE_MONTHS = 60
SIGNALS = ("momentum", "value", "carry")


def momentum(x: pd.DataFrame) -> pd.DataFrame:
    lx = np.log1p(x)
    return lx.shift(1).rolling(MOM_MONTHS, min_periods=MOM_MONTHS).sum()


def value(x: pd.DataFrame, level: pd.DataFrame | None, is_rate: dict) -> pd.DataFrame:
    lx = np.log1p(x)
    rev = -lx.shift(MOM_MONTHS + 1).rolling(VALUE_MONTHS - MOM_MONTHS, min_periods=VALUE_MONTHS - MOM_MONTHS).sum()
    out = rev.copy()
    for a in x.columns:
        if is_rate.get(a):
            out[a] = level[a].shift(1) - level[a].shift(VALUE_MONTHS + 1)
    return out


def carry(c: pd.DataFrame) -> pd.DataFrame:
    return c.shift(1)


def class_z(S: pd.DataFrame, classes: dict) -> pd.DataFrame:
    """Cross-sectional z-score of signal S within each class, date by date."""
    Z = pd.DataFrame(np.nan, index=S.index, columns=S.columns)
    for cls in set(classes.values()):
        cols = [a for a in S.columns if classes[a] == cls]
        sub = S[cols]
        n = sub.notna().sum(axis=1)
        mu, sd = sub.mean(axis=1), sub.std(axis=1, ddof=0)
        z = sub.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)
        z = z.where(sd > 0, 0.0).where(sub.notna())
        Z[cols] = z.where(n >= 2, axis=0)
    return Z


def composite(signals: dict, classes: dict, use=SIGNALS) -> pd.DataFrame:
    """Mean of the available within-class z-scores, re-centred to sum to zero inside each class."""
    zs = [class_z(signals[k], classes) for k in use]
    C = pd.concat(zs).groupby(level=0).mean()
    C = C.reindex(zs[0].index)
    for cls in set(classes.values()):
        cols = [a for a in C.columns if classes[a] == cls]
        C[cols] = C[cols].sub(C[cols].mean(axis=1), axis=0)
    return C
