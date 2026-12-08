"""Step 4, idea 2: does DAILY volatility scaling improve the trend overlay? Pre-registered 8 Dec 2026; scored ONCE.

Data (Ken French data library, regional daily 3-factor files; put in data/regime_model/market/):
    Europe_3_Factors_Daily_CSV.zip, Japan_3_Factors_Daily_CSV.zip, Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip,
    North_America_3_Factors_Daily_CSV.zip  -> columns Mkt-RF and RF (USD, percent), from July 1990
Written before these files were downloaded. Honest scope: the regions overlap markets used in earlier MONTHLY tests
(six markets, the twelve fresh ones; North America is mostly the US, whose daily data were used in vol test v1). What
is new is the daily volatility signal on these regions; the earlier vol failures used monthly volatility only.
Secondary result excluding North America is reported for that reason.

Monthly returns: excess_m = prod(1 + MktRF_d + RF_d) - prod(1 + RF_d) over the trading days of the month.
Signals at month end t, per region:
    sigma_t  = sqrt(252 * mean(MktRF_d^2 over the last 21 trading days up to t))      daily realised vol
    sigma*_t = expanding median of sigma over month ends <= t, needs 60 months             "normal" vol
    v        = min(1, sigma* / sigma)                                                       de-risk only
    g        = 0.5 if sum_{k=1..12} ln(1 + excess_{t-k}) < 0 else 1                        the locked 12-month trend
Strategies (equity sleeve per region, cut goes to cash, equal weight across the four regions, monthly, 10bp per unit
traded): hold (1), trend (g), trend + daily vol (v * g).

PRE-REGISTERED RULE (adopt daily vol): trend + daily vol has a max drawdown at least 1pp smaller than trend alone AND an
annual return no more than 0.25%/yr below trend alone (same bar as the trend-blend test).
Pass -> daily volatility scaling is added to the overlay in a later, separate step (where daily data exist). Fail -> the
overlay stays trend-only and volatility scaling is dropped.
Reported, not decisive: Sharpe, vol, losses in 2008 (Nov 2007-Feb 2009), 2020 Q1, 2022; the same without North America;
hold vs trend.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "data" / "regime_model" / "market"
D = ROOT / "data" / "regime_model"
MARKER = D / "TAA_DAILY_VOL_SCORED"
FILES = {"Europe": "Europe_3_Factors_Daily_CSV.zip", "Japan": "Japan_3_Factors_Daily_CSV.zip",
         "AsiaPac ex Japan": "Asia_Pacific_ex_Japan_3_Factors_Daily_CSV.zip", "North America": "North_America_3_Factors_Daily_CSV.zip"}
COST = 10 / 1e4


def daily(fn):
    z = zipfile.ZipFile(M / fn); text = z.read(z.namelist()[0]).decode("latin-1")
    rows = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and len(p[0]) == 8 and p[0].isdigit():
            rows.append((pd.Timestamp(p[0]), float(p[1]) / 100, float(p[4]) / 100))
    out = pd.DataFrame(rows, columns=["date", "mkt_rf", "rf"]).set_index("date")
    return out.mask(out <= -0.9999).dropna()                          # French marks missing data as -99.99


def region_signals(d):
    me = d.groupby(pd.Grouper(freq="ME"))
    xs = me.apply(lambda g: np.prod(1 + g.mkt_rf + g.rf) - np.prod(1 + g.rf))
    sig = me.apply(lambda g: np.nan).astype(float)
    for t in xs.index:
        last = d.loc[:t].tail(21)["mkt_rf"]
        sig[t] = np.sqrt(252 * np.mean(last ** 2)) if len(last) == 21 else np.nan
    star = sig.expanding(60).median()
    v = np.minimum(1.0, star / sig)
    g = np.where(np.log1p(xs).shift(1).rolling(12, min_periods=12).sum() < 0, 0.5, 1.0)
    return xs, v, pd.Series(g, index=xs.index), star


def portfolio(X, W):
    """Return earned in month t+1 from weights decided at t; equal weight across regions; cut to cash (0 excess)."""
    W = W.div(W.shape[1]); r = (W.shift(1) * X).sum(axis=1, min_count=1)
    tc = COST * W.diff().abs().sum(axis=1).shift(1)
    return (r - tc).dropna()


def dd(r):
    w = np.cumprod(1 + r.to_numpy()); return float(np.min(w / np.maximum.accumulate(w) - 1))


def summ(r):
    return {"ann return": float(r.mean() * 12), "ann vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(12)), "max drawdown": dd(r),
            "2008": float(np.prod(1 + r.loc["2007-11":"2009-02"]) - 1), "2020 Q1": float(np.prod(1 + r.loc["2020-01":"2020-03"]) - 1),
            "2022": float(np.prod(1 + r.loc["2022-01":"2022-09"]) - 1)}


def run(regions):
    X, V, G = {}, {}, {}
    for name in regions:
        X[name], V[name], G[name], _ = region_signals(daily(FILES[name]))
    X, V, G = pd.DataFrame(X), pd.DataFrame(V), pd.DataFrame(G)
    ok = V.notna().all(axis=1) & G.notna().all(axis=1) & X.notna().all(axis=1)
    start = ok[ok].index[0]
    X, V, G = X.loc[start:], V.loc[start:], G.loc[start:]
    R = {"hold": portfolio(X, pd.DataFrame(1.0, X.index, X.columns)), "trend": portfolio(X, G), "trend + daily vol": portfolio(X, G * V)}
    j = R["hold"].index.intersection(R["trend"].index).intersection(R["trend + daily vol"].index)[1:]
    return {k: r.loc[j] for k, r in R.items()}


def main():
    assert not MARKER.exists(), "the daily vol test was already scored"
    R = run(list(FILES))
    res = {"window": [str(R["hold"].index[0].date()), str(R["hold"].index[-1].date()), len(R["hold"])],
           **{k: summ(r) for k, r in R.items()}}
    cut = dd(R["trend + daily vol"]) - dd(R["trend"]); gap = (R["trend + daily vol"].mean() - R["trend"].mean()) * 12
    res["rule"] = {"dd cut vs trend pp": cut * 100, "return gap vs trend %/yr": gap * 100,
                   "pass": bool(cut >= 0.01 and gap >= -0.0025)}
    R2 = run([k for k in FILES if k != "North America"])
    res["without North America"] = {k: summ(r) for k, r in R2.items()}
    (D / "taa_daily_vol_test.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(R).to_csv(D / "taa_daily_vol_test_months.csv")
    MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
