"""Gain from the three macro and market signal LEANS on top of the 60/40 + trend overlay + currency sleeve, for the US
(scripts/deck/us_combo_check.py) and six-market (scripts/taa_combo_check.py) portfolios (Chloe, 11 Dec 2026).

Lean = tilt position minus the static (usual-direction) position of the three-pick tilt portfolio in
scripts/macro_followups/tilt_test.py, scaled with the same equal-risk weights and 5% vol scale, times 0.4 (the size used on
the earlier comparison, fixed before that run). Common window only (signals sized from 2006). NOT a clean out-of-sample test:
the three pairs were picked after seeing the main study's results. Run from the repo root.
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.argv = ['x']
src = open('scripts/macro_followups/tilt_test.py').read(); src = src[:src.index("pstat = {}")]
g = {'__file__': 'scripts/macro_followups/tilt_test.py'}; exec(src, g); port = g['port']
vol = port['static'].rolling(36, min_periods=24).std().shift(1) * np.sqrt(12); sc = (0.05 / vol).clip(upper=5)
LEAN = ((port['tilt'] - port['static']) * sc).dropna() * 0.4; LEAN.index = LEAN.index + pd.offsets.MonthEnd(0)
import regime_money_test as mt, taa_v2_backtest as vb, taa_combo_check as tc
from taa_inputs import vol_trend_v2 as v2, multi_data as md
cfg = v2.load_config()
F = pd.read_csv("data/regime_model/taa_fx_test_months.csv", index_col=0, parse_dates=True)["ret"]; F.index = F.index + pd.offsets.MonthEnd(0)
def stats(x):
    w = np.cumprod(1 + x); y = np.expm1(np.log1p(x).rolling(12).sum()).dropna()
    return dict(sharpe=float(x.mean() / x.std() * np.sqrt(12)), ret=float(x.mean() * 12), mdd=float((w / np.maximum.accumulate(w) - 1).min()),
                es1=float(x[x <= x.quantile(.05)].mean()), es12=float(y[y <= y.quantile(.05)].mean()))
out = {}
# US
R = mt.returns()
A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
classes = {"equity": "equity", "treasury_10y": "rates"}; w0 = cfg["universes"]["live_us_2asset"]["saa_weights"]
saa_fn = lambda inv: np.array([w0["equity"], w0["treasury_10y"]])
costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][c] for c in classes.values()] + [0]) / 1e4
S = {m: vb.simulate(X, classes, saa_fn, cfg, X.loc["1973-01-31":].index, costs, m)["xs"] for m in ("none", "trend")}
for k in S: S[k].index = S[k].index + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
j = S["none"].index.intersection(F.index).intersection(LEAN.index)
out["US"] = {"window": [str(j[0].date()), str(j[-1].date()), len(j)],
             "60/40": stats(S["none"].loc[j]), "+ overlay and sleeve": stats((S["trend"] + 0.5 * F).loc[j]),
             "+ overlay, sleeve and signal lean": stats((S["trend"] + 0.5 * F + LEAN).loc[j])}
# six markets
X6, _, _, cl6 = md.intl_universe(); u = cfg["universes"]["international_test"]; assets = list(X6.columns)
c6 = np.r_[[cfg["costs_bp_per_unit_traded"]["value"][cl6[a]] for a in assets], 0] / 1e4
def saa6(inv):
    w = np.zeros(len(assets))
    for k, wk in u["class_weights"].items():
        idx = np.array([cl6[a] == k for a in assets]) & inv
        if idx.any(): w[idx] = wk / idx.sum()
    return w / w.sum()
d6 = X6.loc[u["window"][0]:u["window"][1]].index
B = vb.simulate(X6, cl6, saa6, cfg, d6, c6, "none")["xs"]; T = vb.simulate(X6, cl6, saa6, cfg, d6, c6, "trend")["xs"]
B.index = B.index + pd.offsets.MonthEnd(1); T.index = T.index + pd.offsets.MonthEnd(1)
B.index = B.index + pd.offsets.MonthEnd(0); T.index = T.index + pd.offsets.MonthEnd(0)
j6 = B.index.intersection(T.index).intersection(F.index).intersection(LEAN.index)
out["six markets"] = {"window": [str(j6[0].date()), str(j6[-1].date()), len(j6)],
                      "60/40": stats(B.loc[j6]), "+ overlay and sleeve": stats((T + 0.5 * F).loc[j6]),
                      "+ overlay, sleeve and signal lean": stats((T + 0.5 * F + LEAN).loc[j6])}
json.dump(out, open("data/regime_model/signals_lean_on_top.json", "w"), indent=1)
for p, r in out.items():
    print(p, r["window"])
    for k, v in r.items():
        if k != "window": print(f"  {k:36s}", {a: round(b * (1 if a == 'sharpe' else 100), 2) for a, b in v.items()})
