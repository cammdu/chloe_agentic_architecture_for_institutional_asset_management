"""Walk-forward run and scoring of the return model (regime_model/return_model.py; spec and pass rule there).
Development 1973-2014 only. Writes data/regime_model/return_model_dev.json (archived, never overwritten)."""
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

ASSETS = {"equity": "eq_xs", "treasury": "tsy_xs", "credit": "credit_xs"}
MIN_ROWS = 120             # at least 10 years of resolved rows before an asset is forecast


def nw_mean_p(x, lags=5):
    x = x - x.mean() + x.mean(); n = len(x); c = x - x.mean()
    lrv = c @ c / n + sum(2 * (1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    t = x.mean() / np.sqrt(lrv / n)
    return float(t), float(norm.sf(t))


def main():
    X, _, f = data()
    R = mt.returns()
    Y = pd.DataFrame({a: R[c].rolling(3).sum().shift(-3) for a, c in ASSETS.items()})   # row d: months d+1..d+3
    dates = X.loc[fm.FIRST_FORECAST:"2014-12-31"].index
    F = {k: {} for k in ("model", "mean", "trend")}
    models = None
    for d in dates:
        if models is None or d.month == 1:
            cut = d - pd.offsets.MonthEnd(3)
            models = {}
            for a in ASSETS:     # per asset: credit returns exist only from 1986 (daily Baa yields start then)
                T = X.loc[fm.FEATURE_START:cut, list(fm.FEATURES)].join(Y[a]).dropna()
                if len(T) >= MIN_ROWS:
                    models[a] = (rm.fit(T[list(fm.FEATURES)].to_numpy(), T[a].to_numpy()),
                                 rm.fit(T[["trend"]].to_numpy(), T[a].to_numpy()), T[a].mean())
        x = X.loc[d, list(fm.FEATURES)].to_numpy(float); xt = X.loc[[d], ["trend"]].to_numpy(float)[0]
        for a, (m, mtr, mean) in models.items():
            F["model"][(d, a)] = rm.predict(m, x); F["trend"][(d, a)] = rm.predict(mtr, xt); F["mean"][(d, a)] = mean
    F = {k: pd.Series(v).unstack() for k, v in F.items()}
    res = {"months": [str(dates[0].date()), str(dates[-1].date()), len(dates)], "assets": {}}
    for a in ASSETS:
        y = Y.loc[dates, a].to_numpy(); ok = ~np.isnan(y) & ~np.isnan(F["model"][a].reindex(dates).to_numpy())
        fm_, fb, ft = (F[k][a].reindex(dates).to_numpy()[ok] for k in ("model", "mean", "trend"))
        yy = y[ok]
        r = {"months scored": int(ok.sum()), "first": str(dates[ok][0].date())}
        for name, fc in (("model", fm_), ("trend only", ft)):
            adj = (yy - fb) ** 2 - ((yy - fc) ** 2 - (fb - fc) ** 2)
            t, p = nw_mean_p(adj)
            r[name] = {"OOS R2": float(1 - np.sum((yy - fc) ** 2) / np.sum((yy - fb) ** 2)), "Clark-West p": p}
        res["assets"][a] = r
    Rm = R.copy(); Rm.index = Rm.index - pd.offsets.MonthEnd(1)
    Rs = Rm.reindex(dates).dropna(subset=["tsy_tot", "eq_xs"])
    delta = (F["model"]["equity"] - F["model"]["treasury"]) - (F["mean"]["equity"] - F["mean"]["treasury"])
    w = rm.weight(delta.reindex(Rs.index).to_numpy())
    eq = Rs["eq_xs"].to_numpy() + Rs["rf"].to_numpy(); bd = Rs["tsy_tot"].to_numpy()
    w_prev = np.r_[rm.W_BASE, w[:-1]]
    r = w * eq + (1 - w) * bd - 0.001 * np.abs(w - w_prev) * 2
    xs = r - Rs["rf"].to_numpy(); wealth = np.cumprod(1 + r)
    res["strategy: model tilt"] = {"ann return": float(wealth[-1] ** (12 / len(r)) - 1), "ann vol": float(np.std(r) * np.sqrt(12)),
                                   "sharpe": float(xs.mean() / xs.std() * np.sqrt(12)),
                                   "max drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
                                   "mean equity weight": float(w.mean()), "turnover per year": float(np.abs(w - w_prev).sum() * 12 / len(w))}
    tr = (1 + f["eq_xs"] + f["rf"]).cumprod(); trend = (tr / tr.rolling(10).mean() - 1).reindex(Rs.index)
    res["strategy: trend rule"] = mt.strategy(trend.to_numpy() < 0, Rs)
    res["strategy: static 60/40"] = mt.strategy(np.zeros(len(Rs), bool), Rs)
    e = res["assets"]["equity"]["model"]; s = res["strategy: model tilt"]["sharpe"]
    res["pass rule"] = {"(1) equity OOS R2 > 0, Clark-West p < 0.05": bool(e["OOS R2"] > 0 and e["Clark-West p"] < 0.05),
                        "(2) Sharpe >= 60/40 and trend rule": bool(s >= res["strategy: static 60/40"]["sharpe"] and s >= res["strategy: trend rule"]["sharpe"])}
    res["pass rule"]["passes"] = all(res["pass rule"].values())
    preserve(rc.D / "return_model_dev.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
