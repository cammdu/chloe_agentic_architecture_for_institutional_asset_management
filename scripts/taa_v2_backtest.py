"""Volatility + trend TAA, VERSION 2 (taa_inputs/vol_trend_v2.py, config_v2.json). New script; v1 files untouched.

    python scripts/taa_v2_backtest.py --dev    US multi-asset 1973-2014 (development / context, not a clean test)
    python scripts/taa_v2_backtest.py --test   UK, Japan, Germany, France, Italy, Canada: equities (USD) and 10y
                                               government bonds (hedged), 1980 on; scored ONCE (marker file)

Written and committed before any v2 result. Data and return formulas: taa_inputs/multi_data.py (monthly).
An asset is investable at month end d once it has 60 months of returns (needed for the normal-volatility median)
and its month d+1 return exists; SAA weights are renormalised within each class over investable assets; a month is
used when every class has at least one investable asset. Cash (excess return 0) is the last asset.
Benchmark: the SAA through the same machinery with no tilt (same band, turnover cap and costs).

PRE-REGISTERED PASS RULE (test only): v2 passes if BOTH
    (1) Moreira-Muir alpha (OLS of v2 excess on SAA excess, Newey-West 6 lags) > 0 with one-sided p < 0.05
    (2) max drawdown of v2 no deeper than the SAA's
Reported, not decisive: Sharpe, volatility only (no trend), trend only (no volatility), subperiods.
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
from regime_model.results_archive import preserve  # noqa: E402
from taa_inputs import multi_data as md, vol_trend_v2 as v2  # noqa: E402

MARKER = rc.D / "TAA_V2_TEST_SCORED"


def simulate(X, classes, saa_fn, cfg, dates, costs, mode="both", live=False):
    """live=True: also return the decision at the last date, whose next-month return is not known yet."""
    sig, star, tsm = v2.vol(X), v2.normal(v2.vol(X)), v2.trend(X)
    fast = v2.trend_n(X, v2.FAST_MONTHS) if mode == "blend" else None
    assets = list(X.columns); n = len(assets)
    win, shrink = cfg["risk_model"]["window_months"], cfg["risk_model"]["shrink_to_diagonal"]
    w = None; rows = []
    for d in dates:
        nxt = d + pd.offsets.MonthEnd(1)
        last = nxt not in X.index
        if last and not live:
            break
        inv = np.array([X.loc[:d, a].notna().sum() >= v2.NORMAL_MIN_MONTHS and (last or np.isfinite(X.at[nxt, a])) for a in assets])
        if any(not inv[[classes[a] == k for a in assets]].any() for k in set(classes.values())):
            continue
        saa = np.r_[saa_fn(inv), 0.0]
        w = saa.copy() if w is None else w
        w = np.r_[np.where(inv, w[:-1], 0.0), w[-1]]; w = w / w.sum()
        if mode == "none":
            s = np.ones(n)
        elif mode == "blend":
            s = v2.scales_blend(tsm.loc[d].to_numpy(float), fast.loc[d].to_numpy(float))
        else:
            s_sig = sig.loc[d].to_numpy(float) if mode != "trend" else np.full(n, np.nan)
            s_tsm = tsm.loc[d].to_numpy(float) if mode != "vol" else np.full(n, np.nan)
            s = v2.scales(s_sig, star.loc[d].to_numpy(float), s_tsm)
        H = np.c_[np.nan_to_num(X.loc[:d].tail(win).to_numpy()), np.zeros(win)]
        S = np.cov(H, rowvar=False); Sigma = (1 - shrink) * S + shrink * np.diag(np.diag(S))
        o = v2.decide(w, saa, s, Sigma, costs, cfg)
        wn = o["new_holdings"]
        if last:
            return pd.DataFrame(rows).set_index("date"), {"date": d, "assets": assets + ["cash"], "saa": saa.round(6).tolist(),
                    "scale": np.round(s, 4).tolist(), "holdings_before": np.round(w, 6).tolist(), "target": np.round(o["target"], 6).tolist(),
                    "trade": np.round(o["trade"], 6).tolist(), "new_holdings": np.round(wn, 6).tolist(),
                    "tracking_error": o["tracking_error"], "cost": o["cost"], "reasons": o["reasons"]}
        r = np.r_[np.nan_to_num(X.loc[nxt].to_numpy(float)), 0.0]
        rows.append({"date": d, "xs": float(wn @ r - o["cost"]), "cash": wn[-1], "traded": float(np.abs(o["trade"]).sum() / 2),
                     "cost": o["cost"], "te": o["tracking_error"]})
        g = wn * (1 + r); w = g / g.sum()
    out = pd.DataFrame(rows).set_index("date")
    return (out, None) if live else out


def stats(x):
    w = np.cumprod(1 + x)
    return {"ann excess return": float(x.mean() * 12), "ann vol": float(x.std() * np.sqrt(12)),
            "sharpe": float(x.mean() / x.std() * np.sqrt(12)), "max drawdown": float(np.min(w / np.maximum.accumulate(w) - 1))}


def alpha(y, x, lags=6):
    Xc = np.column_stack([np.ones(len(x)), x]); b = np.linalg.lstsq(Xc, y, rcond=None)[0]
    e = y - Xc @ b; n = len(e)
    S = (Xc * e[:, None]).T @ (Xc * e[:, None]) / n
    for k in range(1, lags + 1):
        G = (Xc[k:] * e[k:, None]).T @ (Xc[:-k] * e[:-k, None]) / n; S += (1 - k / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(Xc.T @ Xc / n); se = float(np.sqrt((Q @ S @ Q / n)[0, 0]))
    return {"per year": float(b[0] * 12), "beta": float(b[1]), "NW t": float(b[0] / se), "one-sided p": float(norm.sf(b[0] / se))}


def compare(T, B):
    j = T.index.intersection(B.index); T, B = T.loc[j], B.loc[j]
    return {"window": [str(j[0].date()), str(j[-1].date()), len(j)],
            "v2": {**stats(T["xs"].to_numpy()), "mean cash": float(T["cash"].mean()), "turnover per year": float(T["traded"].mean() * 12),
                   "cost per year": float(T["cost"].mean() * 12)},
            "SAA (same band and costs)": stats(B["xs"].to_numpy()),
            "alpha": alpha(T["xs"].to_numpy(), B["xs"].to_numpy())}


def run(universe, X, classes, cfg):
    u = cfg["universes"][universe]; assets = list(X.columns)
    costs = np.r_[[cfg["costs_bp_per_unit_traded"]["value"][classes[a]] for a in assets], 0] / 1e4
    base = np.array([u["saa_weights"].get(a, 0.0) for a in assets]) if "saa_weights" in u else None
    cls_w = ({k: sum(base[i] for i, a in enumerate(assets) if classes[a] == k) for k in set(classes.values())}
             if base is not None else u["class_weights"])

    def saa_fn(inv):
        w = np.zeros(len(assets))
        for k, wk in cls_w.items():
            idx = np.array([classes[a] == k for a in assets]) & inv
            if idx.any():
                w[idx] = wk / idx.sum() if base is None else base[idx] / base[idx].sum() * wk
        return w / w.sum()

    dates = X.loc[u["window"][0]:u["window"][1]].index
    B = simulate(X, classes, saa_fn, cfg, dates, costs, "none")
    T = simulate(X, classes, saa_fn, cfg, dates, costs, "both")
    res = {"universe": universe, "role": u["role"], "assets": assets, "main": compare(T, B),
           "volatility only": compare(simulate(X, classes, saa_fn, cfg, dates, costs, "vol"), B),
           "trend only": compare(simulate(X, classes, saa_fn, cfg, dates, costs, "trend"), B), "subperiods": {}}
    for lab, (a, b) in {"before 2000": ("1900", "1999-12-31"), "2000-2014": ("2000", "2014-12-31"), "2015 on": ("2015", "2030")}.items():
        if len(T.loc[a:b]) > 24:
            res["subperiods"][lab] = compare(T.loc[a:b], B.loc[a:b])
    return res, T.join(B[["xs"]].rename(columns={"xs": "saa_xs"}))


def main():
    cfg = v2.load_config()
    if "--test" in sys.argv:
        assert not MARKER.exists(), "the v2 test was already scored"
        X, _, _, classes = md.intl_universe(); name = "taa_v2_test_intl"
        res, T = run("international_test", X, classes, cfg)
        m = res["main"]
        res["pass rule"] = "alpha > 0 with one-sided NW(6) p < 0.05 AND max drawdown no deeper than SAA"
        res["pass"] = bool(m["alpha"]["per year"] > 0 and m["alpha"]["one-sided p"] < 0.05
                           and m["v2"]["max drawdown"] >= m["SAA (same band and costs)"]["max drawdown"])
    else:
        X, _, _, classes = md.us_universe(); name = "taa_v2_dev_us"
        res, T = run("us_development", X, classes, cfg)
    preserve(rc.D / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    T.to_csv(preserve(rc.D / f"{name}_months.csv"))
    if "--test" in sys.argv:
        MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
