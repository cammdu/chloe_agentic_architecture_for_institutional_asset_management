"""US 60/40 version of taa_combo_check.py (Chloe, 10 Dec 2026): Sharpe, max drawdown and expected shortfall with and without
the trend overlay and the FX sleeve (x0.5, as in taa_combo_check.py), net of costs, excess over cash. Run from the repo root."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'.'); sys.path.insert(0,'scripts'); sys.argv=['x']
import regime_money_test as mt, taa_v2_backtest as vb
from taa_inputs import vol_trend_v2 as v2
R = mt.returns()
A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
cfg = v2.load_config(); classes = {"equity": "equity", "treasury_10y": "rates"}
w0 = cfg["universes"]["live_us_2asset"]["saa_weights"]; saa_fn = lambda inv: np.array([w0["equity"], w0["treasury_10y"]])
costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][c] for c in classes.values()] + [0]) / 1e4
dates = X.loc["1973-01-31":].index
S = {m: vb.simulate(X, classes, saa_fn, cfg, dates, costs, m)["xs"] for m in ("none", "trend", "both")}
F = pd.read_csv("data/regime_model/taa_fx_test_months.csv", index_col=0, parse_dates=True)["ret"]
for s in S.values(): s.index = s.index + pd.offsets.MonthEnd(0)
F.index = F.index + pd.offsets.MonthEnd(0)
# returns are stored at the decision month d and earned in d+1: align FX (indexed by month earned) to that
S = {k: v.copy() for k, v in S.items()}
for k in S: S[k].index = S[k].index + pd.offsets.MonthEnd(1)
idx = S["none"].index.intersection(F.index)
print("window", idx.min().date(), idx.max().date(), len(idx))
P = {"US 60/40 alone": S["none"], "+ currencies, no overlay": S["none"] + 0.5 * F, "+ trend overlay, no currencies": S["trend"],
     "+ trend overlay + currencies": S["trend"] + 0.5 * F, "+ vol & trend overlay (live) + currencies": S["both"] + 0.5 * F,
     "+ vol & trend overlay (live), no currencies": S["both"]}
def row(x, k):
    x = x.loc[idx]; w = np.cumprod(1 + x); dd = (w / np.maximum.accumulate(w) - 1).min()
    es = x[x <= x.quantile(.05)].mean(); y = np.expm1(np.log1p(x).rolling(12).sum()).dropna(); es12 = y[y <= y.quantile(.05)].mean()
    return f"{k:44s} SR {x.mean()/x.std()*np.sqrt(12):.2f} ret {x.mean()*1200:5.2f} vol {x.std()*np.sqrt(12)*100:5.2f} MDD {dd*100:6.1f} ES1 {es*100:5.2f} ES12 {es12*100:6.1f}"
for k, x in P.items(): print(row(x, k))
for a, b in [("1984", "1999"), ("2000", "2014"), ("2015", "2025")]:
    sub = idx[(idx >= a) & (idx <= b + "-12-31")]
    print(a, b, {k: round(float(P[k].loc[sub].mean() / P[k].loc[sub].std() * np.sqrt(12)), 2) for k in list(P)[:4]})
g = (P["+ trend overlay + currencies"] - P["US 60/40 alone"]).loc[idx]
r5 = g.rolling(60).mean() * 12
print("worst 5y gap trend+fx vs 60/40 %/yr", round(float(r5.min()) * 100, 2), r5.idxmin().date())
g2 = (P["+ vol & trend overlay (live) + currencies"] - P["US 60/40 alone"]).loc[idx]; r52 = g2.rolling(60).mean() * 12
print("worst 5y gap live+fx", round(float(r52.min()) * 100, 2), r52.idxmin().date())
import json
def stats(x):
    x = x.loc[idx]; w = np.cumprod(1 + x); y = np.expm1(np.log1p(x).rolling(12).sum()).dropna()
    return {"sharpe": float(x.mean() / x.std() * np.sqrt(12)), "ret": float(x.mean() * 12), "vol": float(x.std() * np.sqrt(12)),
            "mdd": float((w / np.maximum.accumulate(w) - 1).min()), "es1": float(x[x <= x.quantile(.05)].mean()),
            "es12": float(y[y <= y.quantile(.05)].mean())}
json.dump({"window": [str(idx.min().date()), str(idx.max().date()), int(len(idx))], "fx_mult": 0.5,
           "rows": {k: stats(x) for k, x in P.items()}, "worst_5y_gap_trend_fx": float(r5.min()), "worst_5y_gap_end": str(r5.idxmin().date())},
          open("data/regime_model/us_combo_check.json", "w"), indent=1)
# aligned monthly net returns of the four portfolios (indexed by the month earned), for the bootstrap
pd.DataFrame({"saa": P["US 60/40 alone"], "fx": P["+ currencies, no overlay"], "overlay": P["+ trend overlay, no currencies"],
              "full": P["+ trend overlay + currencies"]}).loc[idx].to_csv("data/regime_model/us_combo_months.csv")
