"""The 1-December-style stage-7 decision taken at EVERY month end, scored at 1, 3, 6 and 12 months.

Generalises scripts/deck/example_2022.py from one date to all of them, with the same definitions:
    trend overlay   active weights (target - strategic) x cumulative asset returns, % of the portfolio (US 60/40)
    signal tilts    (exposure - 1) x cumulative pair return, per 100 of the trade's usual position
    currency sleeve weights x cumulative currency excess returns, per 100 of sleeve notional
Each decision's positions are held unchanged for h months. Decisions overlap, so t-statistics use Newey-West with
h-1 lags (h=1: 0 lags). The sample is the set of month ends at which all five positions exist and every 12-month
outcome is known, so every horizon is scored on the same decisions. Signals are walk-forward (no look-ahead);
overlay and currency weights use only data up to the decision date. Cached data only; no API key.

    python scripts/deck/stage7_by_horizon.py  ->  data/regime_model/stage7_by_horizon.json (+ _months.csv)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["x"]
import macro_cross_study as m  # noqa: E402
import regime_money_test as mt  # noqa: E402
from taa_inputs import fx, vol_trend_v2 as v2  # noqa: E402

HS = (1, 3, 6, 12)


def cum_fwd(r, h):
    """Cumulative simple return over months t+1..t+h, stored at t."""
    lr = np.log1p(r)
    return np.expm1(lr.rolling(h, min_periods=h).sum().shift(-h))


G = {}  # name -> DataFrame of gains, columns = horizons, index = decision month end

# ---------------------------------------------------------------- trend overlay
R = mt.returns()
A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
cfg = v2.load_config()
saa = np.r_[[cfg["universes"]["live_us_2asset"]["saa_weights"][k] for k in ("equity", "treasury_10y")], 0.0]
costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][c] for c in ("equity", "rates")] + [0]) / 1e4
sig, star, tsm = v2.vol(X), v2.normal(v2.vol(X)), v2.trend(X)
win, shrink = cfg["risk_model"]["window_months"], cfg["risk_model"]["shrink_to_diagonal"]
act = {}
for d in X.loc["1973-01-31":].index:
    if (X.loc[:d].notna().sum() < v2.NORMAL_MIN_MONTHS).any():
        continue
    s = v2.scales(sig.loc[d].to_numpy(float), star.loc[d].to_numpy(float), tsm.loc[d].to_numpy(float))
    H = np.c_[np.nan_to_num(X.loc[:d].tail(win).to_numpy()), np.zeros(win)]
    S = np.cov(H, rowvar=False); Sigma = (1 - shrink) * S + shrink * np.diag(np.diag(S))
    o = v2.decide(saa.copy(), saa, s, Sigma, costs, cfg)
    act[d] = np.asarray(o["target"]) - saa
act = pd.DataFrame(act, index=A.columns).T
C = {h: pd.DataFrame({c: cum_fwd(A[c], h) for c in A.columns}) for h in HS}
G["overlay"] = pd.DataFrame({h: (act * C[h].reindex(act.index)).sum(axis=1, min_count=3) for h in HS})

# ---------------------------------------------------------------- the three signal tilts (as current_exposure.py)
RA = m.assets(); V = m.variables(); idx = pd.date_range(m.T0, m.LAST_COMPLETE, freq="ME")
for v, a, b, hh in [("infl_dir", "cash", "us_eq", 6), ("p_rec", "ust2", "baa", 12), ("dvix", "aaa", "baa", 3)]:
    y = m.fwd(RA[a], RA[b], hh, 0).reindex(idx).to_numpy(); x = V[v].reindex(idx).to_numpy()
    f, mu, _, _ = m.walk_forward(x, y, hh, 0)
    s0 = pd.Series(np.sign(mu), index=idx); dd = pd.Series(f - mu, index=idx); sd = dd.rolling(60, min_periods=24).std().shift(1)
    tilt = pd.Series(np.clip(1 + 0.5 * (dd / sd).to_numpy() * s0.to_numpy(), 0, 2), index=idx)
    expo = tilt.rolling(hh, min_periods=1).mean()
    # usual direction at each decision: A over B if s0 > 0, else B over A
    pr = {h: (cum_fwd(RA[a], h) - cum_fwd(RA[b], h)).reindex(idx) * s0 for h in HS}
    G[v] = pd.DataFrame({h: (expo - 1) * pr[h] for h in HS}).where(s0 != 0)

# ---------------------------------------------------------------- currency sleeve
fcfg = fx.load_config(); S_, Rr, r_us = fx.load(fcfg)
xr = fx.excess_returns(S_, Rr, r_us)
carry, mom = fx.signals(xr, Rr, r_us, fcfg["momentum_months"])
CX = {h: pd.DataFrame({c: cum_fwd(xr[c], h) for c in xr.columns}) for h in HS}
rows = {}
for d in xr.index:
    w, _ = fx.weights_at(xr, carry, mom, fcfg, d)
    if w is None:
        continue
    rows[d] = {h: float((w * CX[h].loc[d]).sum()) if CX[h].loc[d, w[w != 0].index].notna().all() else np.nan for h in HS}
G["fx"] = pd.DataFrame(rows).T

# ---------------------------------------------------------------- common sample and scoring
for k in G:
    G[k].index = G[k].index + pd.offsets.MonthEnd(0)
common = None
for k, g in G.items():
    ok = g.dropna().index
    common = ok if common is None else common.intersection(ok)
order = ["overlay", "infl_dir", "p_rec", "dvix", "fx"]
res = {"first": str(common.min().date()), "last": str(common.max().date()), "n": int(len(common)), "rows": {}}
for k in order:
    g = G[k].loc[common]
    res["rows"][k] = {str(h): {"mean": float(g[h].mean()), "hit": float((g[h] > 0).mean()),
                                "t": float(m.nw_t_mean(g[h].to_numpy(), max(h - 1, 0)))} for h in HS}
tot = sum(G[k].loc[common] for k in order)          # simple sum across rows (different units; for the 'all five' line only)
# the overlay as insurance: its gain when the 60/40 mix had its worst 10% of h-month outcomes, and in the rest
mix = 0.6 * A["equity"] + 0.4 * A["treasury_10y"]
res["overlay_worst10"] = {}
for h in HS:
    c = cum_fwd(mix, h); c.index = c.index + pd.offsets.MonthEnd(0); c = c.reindex(common)
    bad = c <= c.quantile(0.10); g = G["overlay"].loc[common, h]
    res["overlay_worst10"][str(h)] = {"n": int(bad.sum()), "mix_mean": float(c[bad].mean()), "gain_worst": float(g[bad].mean()),
                                      "gain_rest": float(g[~bad].mean())}
res["helped_share"] = {str(h): float(np.mean([res["rows"][k][str(h)]["hit"] for k in order])) for h in HS}
# where the two worked examples fall
for dte in ("2022-11-30", "2023-01-31"):
    t = pd.Timestamp(dte)
    res.setdefault("examples", {})[dte] = {k: {str(h): (float(G[k].at[t, h]) if t in G[k].index else None) for h in HS} for k in order}
out = ROOT / "data/regime_model/stage7_by_horizon.json"
out.write_text(json.dumps(res, indent=1))
pd.concat({k: G[k].loc[common] for k in order}, axis=1).to_csv(ROOT / "data/regime_model/stage7_by_horizon_months.csv")
print(json.dumps({k: res[k] for k in ("first", "last", "n")}))
for k in order:
    print(k, {h: (round(v["mean"] * 100, 2), round(v["hit"] * 100), round(v["t"], 1)) for h, v in res["rows"][k].items()})
print("examples", json.dumps(res["examples"]))
