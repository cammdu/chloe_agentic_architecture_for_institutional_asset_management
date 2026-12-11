"""US 60/40 with and without the macro and market signal trades (Chloe, 11 Dec 2026). Run from the repo root.

Rules fixed before the first run:
  * signal sleeve = the three-pick tilt portfolio from scripts/macro_followups/tilt_test.py (equal risk, 5% vol target,
    net of costs), multiplied by 0.4 so it runs near 2% vol, the same budget as the currency sleeve (x0.5 of ~4%)
  * 60/40, trend overlay and currency sleeve exactly as scripts/deck/us_combo_check.py
  * common window = months present in every series; returns are excess over cash, aligned to the month earned
NOT a clean out-of-sample test: the three signal pairs were picked after seeing the main study's results.
"""
import sys, re, json, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.argv = ['x']
SIG_MULT = 0.4
# --- signal sleeve: run tilt_test.py's code up to the portfolio, without writing its outputs
src = open('scripts/macro_followups/tilt_test.py').read()
src = src[:src.index("pstat = {}")]
g = {'__file__': 'scripts/macro_followups/tilt_test.py'}; exec(src, g)
port = g['port']
vol = port['static'].rolling(36, min_periods=24).std().shift(1) * np.sqrt(12)
SIG = (port['tilt'] * (0.05 / vol).clip(upper=5)).dropna() * SIG_MULT
SIG.index = SIG.index + pd.offsets.MonthEnd(0)
# --- 60/40, overlay, currencies as us_combo_check.py
import regime_money_test as mt, taa_v2_backtest as vb
from taa_inputs import vol_trend_v2 as v2
R = mt.returns()
A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
cfg = v2.load_config(); classes = {"equity": "equity", "treasury_10y": "rates"}
w0 = cfg["universes"]["live_us_2asset"]["saa_weights"]; saa_fn = lambda inv: np.array([w0["equity"], w0["treasury_10y"]])
costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][c] for c in classes.values()] + [0]) / 1e4
dates = X.loc["1973-01-31":].index
S = {m: vb.simulate(X, classes, saa_fn, cfg, dates, costs, m)["xs"] for m in ("none", "trend")}
F = pd.read_csv("data/regime_model/taa_fx_test_months.csv", index_col=0, parse_dates=True)["ret"]
F.index = F.index + pd.offsets.MonthEnd(0)
S = {k: v.copy() for k, v in S.items()}
for k in S: S[k].index = S[k].index + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(1)
idx = S["none"].index.intersection(F.index).intersection(SIG.index)
P = {"US 60/40 alone": S["none"],
     "+ trend overlay and currency sleeve": S["trend"] + 0.5 * F,
     "+ macro and market signals": S["none"] + SIG,
     "+ all three": S["trend"] + 0.5 * F + SIG,
     "signal sleeve alone": SIG}
def stats(x):
    x = x.loc[idx]; w = np.cumprod(1 + x); dd = (w / np.maximum.accumulate(w) - 1).min()
    y = np.expm1(np.log1p(x).rolling(12).sum()).dropna()
    return dict(sharpe=x.mean() / x.std() * np.sqrt(12), ret=x.mean() * 12, vol=x.std() * np.sqrt(12), mdd=dd,
                es12=y[y <= y.quantile(.05)].mean())
out = {"window": [str(idx.min().date()), str(idx.max().date()), len(idx)], "sig_mult": SIG_MULT,
       "rows": {k: stats(v) for k, v in P.items()},
       "corr_signals_vs_6040": float(np.corrcoef(SIG.loc[idx], S["none"].loc[idx])[0, 1])}
for a, b in (("2006", "2014"), ("2015", "2024")):
    sub = idx[(idx >= a) & (idx <= b + "-12-31")]
    out[f"sharpe {a}-{b}"] = {k: float(v.loc[sub].mean() / v.loc[sub].std() * np.sqrt(12)) for k, v in P.items()}
json.dump(out, open("data/regime_model/us_signals_combo.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda v: round(float(v), 4)))
