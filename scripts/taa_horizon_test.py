"""Horizon test (Chloe, 4 Dec 2026): 1, 3, 6 and 12 months side by side, on 1973-2014 only. Rules fixed before running.

For each horizon h:
  Return model (regime_model/return_model.py, same features, prior and yearly refits) with targets
      y_h = sum of monthly excess returns over months d+1..d+h, for stocks, 10-year Treasuries and Baa credit;
      a refit at r trains on rows d <= r - h months.
  Scores: out-of-sample R^2 against the expanding historical mean; Clark-West test (one-sided) with Newey-West
      lags = h + 2 to correct for the h-1 months of overlap; also reported: N / h, the number of independent periods.
  Strategies, deciding every h months and holding for h months (10bp per unit traded):
      static 60/40;  trend rule (30% stocks when price < 10-month average at the decision date);
      return-model tilt w_eq = clip(0.6 + 10 * Delta * 3 / h, 0.3, 0.9), Delta = model minus mean forecast of
      (y_eq - y_tsy), scaled to a quarterly-equivalent edge so tilt sizes are comparable across horizons.
Pre-registered picks:
  (a) return-model horizon: the h with the highest equity OOS R^2 among those with Clark-West p < 0.05; none if no h qualifies.
  (b) TAA decision frequency: the h whose trend rule has the highest Sharpe ratio. Both picks are in-sample;
      2015-2024 stays unspent until the version to test there is chosen.
Writes data/regime_model/taa_horizon_test.json (archived, never overwritten).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
import regime_money_test as mt  # noqa: E402
from regime_fall_model import data  # noqa: E402
from regime_model import fall_model as fm, return_model as rm  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from taa_inputs import overlay as ov  # noqa: E402

H = (1, 3, 6, 12)
ASSETS = {"equity": "eq_xs", "treasury": "tsy_xs", "credit": "credit_xs"}
MIN_ROWS = 120


def cw(y, fb, fc, lags):
    adj = (y - fb) ** 2 - ((y - fc) ** 2 - (fb - fc) ** 2)
    n = len(adj); c = adj - adj.mean()
    lrv = c @ c / n + sum(2 * (1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    return float(norm.sf(adj.mean() / np.sqrt(lrv / n)))


def hold(decide_w, h, S):
    """Weights decided at every h-th month and held; returns backtest dict."""
    w = pd.Series(np.nan, index=S.index)
    w.iloc[::h] = decide_w[::h]
    w = w.ffill().to_numpy()
    n = len(S)
    return ov.backtest(w, np.ones(n), (S["eq_xs"] + S["rf"]).to_numpy(), S["tsy_tot"].to_numpy(), S["rf"].to_numpy())


def main():
    X, _, f = data()
    R = mt.returns()
    dates = X.loc[fm.FIRST_FORECAST:"2014-12-31"].index
    Rm = R.copy(); Rm.index = Rm.index - pd.offsets.MonthEnd(1)
    S = Rm.reindex(dates)[["eq_xs", "rf", "tsy_tot"]].dropna()
    tr = (1 + f["eq_xs"] + f["rf"]).cumprod(); trend = (tr / tr.rolling(10).mean() - 1).reindex(S.index).to_numpy()
    res = {"window": [str(dates[0].date()), str(dates[-1].date())], "horizons": {}}
    for h in H:
        Y = pd.DataFrame({a: R[c].rolling(h).sum().shift(-h) for a, c in ASSETS.items()})
        F = {k: {} for k in ("model", "mean")}
        models = None
        for d in dates:
            if models is None or d.month == 1:
                models = {}
                for a in ASSETS:
                    T = X.loc[fm.FEATURE_START:d - pd.offsets.MonthEnd(h), list(fm.FEATURES)].join(Y[a]).dropna()
                    if len(T) >= MIN_ROWS:
                        models[a] = (rm.fit(T[list(fm.FEATURES)].to_numpy(), T[a].to_numpy()), T[a].mean())
            x = X.loc[d, list(fm.FEATURES)].to_numpy(float)
            for a, (m, mean) in models.items():
                F["model"][(d, a)] = rm.predict(m, x); F["mean"][(d, a)] = mean
        F = {k: pd.Series(v).unstack().reindex(dates) for k, v in F.items()}
        r = {"assets": {}}
        for a in ASSETS:
            y = Y.loc[dates, a].to_numpy(); fc = F["model"][a].to_numpy(); fb = F["mean"][a].to_numpy()
            ok = ~np.isnan(y) & ~np.isnan(fc)
            r["assets"][a] = {"OOS R2": float(1 - np.sum((y[ok] - fc[ok]) ** 2) / np.sum((y[ok] - fb[ok]) ** 2)),
                              "Clark-West p": cw(y[ok], fb[ok], fc[ok], h + 2), "months": int(ok.sum()),
                              "independent periods": int(ok.sum() // h)}
        delta = ((F["model"]["equity"] - F["model"]["treasury"]) - (F["mean"]["equity"] - F["mean"]["treasury"])).reindex(S.index)
        w_model = np.clip(0.6 + 10 * delta.to_numpy() * 3 / h, 0.3, 0.9)
        r["static 60/40"] = hold(np.full(len(S), 0.6), h, S)
        r["trend rule"] = hold(ov.equity_weight(trend), h, S)
        r["return-model tilt"] = hold(w_model, h, S)
        res["horizons"][str(h)] = r
    q = {h: v["assets"]["equity"] for h, v in res["horizons"].items() if v["assets"]["equity"]["Clark-West p"] < 0.05}
    res["pick (a) return-model horizon"] = max(q, key=lambda h: q[h]["OOS R2"]) if q else None
    res["pick (b) TAA decision frequency"] = max(res["horizons"], key=lambda h: res["horizons"][h]["trend rule"]["sharpe"])
    preserve(rc.D / "taa_horizon_test.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
