"""Predictive model 1: probability of a 10% stock market fall within 3 months (Chloe, 4 Dec 2026, "Both, falls first").

Spec fixed and committed before any fit was scored.

Target (month end d, US stock market total return index TR from the Fama/French file, Mkt-RF + RF):
    E_d = 1  if  min_{k=1,2,3} TR_{d+k} / TR_d - 1 <= -10%,  else 0       (month-end prices)
    E_d is known only at d + 3 months, so a refit at date r trains on rows d <= r - 3 months.

Features, all known at month end d (market data are never revised):
    spread   = BAA_d - GS10_d                        Moody's Baa minus 10-year Treasury, % (monthly averages)
    dspread  = spread_d - spread_{d-6}
    curve    = GS10_d - TB3MS_d
    trend    = TR_d / mean(TR_{d-9..d}) - 1           price vs its 10-month average
    mom12    = TR_d / TR_{d-12} - 1
    vol6     = sd(r_{d-5..d}) * sqrt(12)              realised volatility of monthly total returns
Model: Bayesian logistic regression, P(E = 1 | x) = 1 / (1 + exp(-x b)), features standardised with the training
mean and sd; prior b ~ N(0, diag(100, 0.3, ..., 0.3)) as in the cycle model (fixed, not tuned); Polya-Gamma
Gibbs (cycle_direct.fit_mlogit with two classes); prediction = mean over draws, floored at 0.002.
Refit every January on all resolved rows since 1962-07 (first month with every feature). First forecast 1973-01.

Benchmarks: climatology (share of resolved months with E = 1); the same logit with trend only; with spread only.
Add-on test (1992-2014 only, where the inputs exist): market features + VIX (month end) + the macro model's
real-time downturn risk D = P(Late-cycle) + P(Recession) at h = 1.

Scores: log loss (natural log, floor 0.002), Brier, skill vs climatology, Diebold-Mariano with Newey-West >= 3 lags
(the 3-month events overlap), one-class ECE with a noise band.
Strategy: 60% stocks / 40% 10-year Treasuries; 30% / 70% when P >= 0.20 (twice the long-run base rate of ~10%);
trend rule: 30% / 70% when trend < 0; static 60/40. 10bp per unit of weight traded.

Pre-registered pass rule on development 1973-2014:
    (1) log-loss skill vs climatology > 0 with DM p < 0.05,  (2) log loss below the trend-only model,
    (3) strategy max drawdown smaller than static 60/40 with a Sharpe ratio at least as high.
Then 2015-2024 (forecasts to 2024-09, the last month whose 3-month outcome is in the data) is scored once with the
same rules. That period's returns were already looked at in the money test, so it is a weaker check than a
fresh holdout; other developed markets and live tracking are the clean tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from .cycle_direct import fit_mlogit

FALL = 0.10
WINDOW = 3
FEATURES = ("spread", "dspread", "curve", "trend", "mom12", "vol6")
FLOOR = 0.002
FEATURE_START = pd.Timestamp("1962-07-31")
FIRST_FORECAST = pd.Timestamp("1973-01-31")
DEFENSIVE_AT = 0.20


def total_return_index(eq_xs: pd.Series, rf: pd.Series) -> pd.Series:
    return (1 + eq_xs + rf).cumprod()


def events(tr: pd.Series) -> pd.Series:
    v = tr.to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(len(v) - WINDOW):
        out[i] = float(np.min(v[i + 1:i + 1 + WINDOW]) / v[i] - 1 <= -FALL)
    return pd.Series(out, index=tr.index)


def market_features(tr: pd.Series, gs10: pd.Series, tb3: pd.Series, baa: pd.Series) -> pd.DataFrame:
    r = tr.pct_change()
    X = pd.DataFrame(index=tr.index)
    X["spread"] = (baa - gs10).reindex(tr.index)
    X["dspread"] = X["spread"] - X["spread"].shift(6)
    X["curve"] = (gs10 - tb3).reindex(tr.index)
    X["trend"] = tr / tr.rolling(10).mean() - 1
    X["mom12"] = tr / tr.shift(12) - 1
    X["vol6"] = r.rolling(6).std() * np.sqrt(12)
    return X


def fit_logit(X: np.ndarray, y: np.ndarray, seed: int, n_iter: int = 1500, burn: int = 300, thin: int = 5):
    """Returns (mean, sd, draws) with draws (M, P) for P(E = 1)."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    # two-class multinomial with class 1 (no fall) as reference: column 0 holds the log-odds of a fall
    d = fit_mlogit(Z, (1 - y).astype(int), 2, seed, n_iter, burn, thin)
    return mu, sd, d[:, :, 0]


def predict_logit(model, x: np.ndarray) -> float:
    mu, sd, draws = model
    z = np.r_[1.0, (x - mu) / sd]
    p = float(expit(draws @ z).mean())
    return min(max(p, FLOOR), 1 - FLOOR)
