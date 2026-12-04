"""Multi-asset relative TAA: US development run and the one-shot international test (Chloe, 4 Dec 2026).

    python scripts/taa_multi_backtest.py --us     US 1973-2014 (development / context; not a clean test)
    python scripts/taa_multi_backtest.py --intl   UK, Japan, Germany, France, Italy, Canada; scored ONCE (marker file)

Everything below was written and committed before any multi-asset result was computed. The US run does NOT feed back
into the design: signal definitions are textbook defaults and the IPS values are the ones locked on 4 Dec 2026.

Universe and timing. Assets and formulas: taa_inputs/multi_data.py. Signals: taa_inputs/relative_signals.py.
Decision rule: taa_inputs/decision_multi.py. Decision at month end d, return earned in month d+1.
An asset is investable at d when its momentum and value signals exist (61 months of history), it has 36 months of
returns for the risk model, and its month d+1 return exists. SAA weights are renormalised inside each class over
the investable assets. A month is used only if every class has at least 2 investable assets.

Benchmark. The SAA run through the SAME machinery with no signals (c = 0): same no-trade band, turnover cap and costs.
So the active return a_t = r_TAA,t - r_SAA,t measures what the signals add after costs and nothing else.
All returns are excess returns over cash (see multi_data.py), so Sharpe = mean / sd * sqrt(12).

PRE-REGISTERED PASS RULE (international test only):
    the TAA step passes if BOTH
    (1) mean net active return > 0 with a one-sided Newey-West (6 lags) p-value < 0.05, and
    (2) Sharpe(TAA) >= Sharpe(SAA).
Secondary, reported but not decisive (many comparisons, read p-values with care): each signal alone (momentum,
value, carry), equity bets only, bond bets only, gross of costs, and subperiods before 2000 / 2000-2014 / 2015 on.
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
from taa_inputs import decision_multi as dm, multi_data as md, relative_signals as rs  # noqa: E402

MARKER = rc.D / "TAA_MULTI_INTL_SCORED"
NW_LAGS = 6


def nw_mean_test(a):
    a = np.asarray(a); n = len(a); e = a - a.mean()
    s = e @ e / n
    for k in range(1, NW_LAGS + 1):
        s += 2 * (1 - k / (NW_LAGS + 1)) * (e[k:] @ e[:-k]) / n
    t = a.mean() / np.sqrt(s / n)
    return float(t), float(norm.sf(t))


def stats(r):
    r = np.asarray(r); w = np.cumprod(1 + r)
    return {"ann excess return": float(r.mean() * 12), "ann vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(12)),
            "max drawdown": float(np.min(w / np.maximum.accumulate(w) - 1))}


def simulate(X, C, ready, classes, saa_fn, cfg, dates, costs, zero=False):
    assets = list(X.columns); cl = [classes[a] for a in assets]
    win, shrink = cfg["risk_model"]["window_months"], cfg["risk_model"]["shrink_to_diagonal"]
    w = None; out = []
    for d in dates:
        nxt = d + pd.offsets.MonthEnd(1)
        if nxt not in X.index:
            break
        inv = np.array([bool(ready.at[d, a]) and X.loc[:d, a].tail(win).notna().sum() == win
                        and np.isfinite(X.at[nxt, a]) for a in assets])
        if any(sum(inv[[c == k for c in cl]]) < 2 for k in set(cl)):
            continue
        saa = saa_fn(inv)
        if w is None:
            w = saa.copy()
        w = np.where(inv, w, 0.0); w = w / w.sum() if w.sum() > 0 else saa.copy()   # leaving assets: sold at no cost
        H = X.loc[:d].tail(win).to_numpy(); H = np.nan_to_num(H)
        S = np.cov(H, rowvar=False); Sigma = (1 - shrink) * S + shrink * np.diag(np.diag(S))
        c = np.zeros(len(assets)) if zero else C.loc[d].to_numpy(float)
        o = dm.decide(w, saa, c, cl, Sigma, costs, cfg, cfg["signals"]["confidence"])
        wn = o["new_holdings"]; rn = np.nan_to_num(X.loc[nxt].to_numpy(float))
        out.append({"date": d, "ret": float(wn @ rn - o["cost"]), "gross": float(wn @ rn), "cost": o["cost"],
                    "traded": float(np.abs(o["trade"]).sum() / 2), "te": o["tracking_error"],
                    **{f"w_{a}": v for a, v in zip(assets, wn)}})
        g = wn * (1 + rn); w = g / g.sum() if g.sum() > 0 else wn
    return pd.DataFrame(out).set_index("date")


def compare(T, B):
    j = T.index.intersection(B.index); T, B = T.loc[j], B.loc[j]
    a = T["ret"] - B["ret"]; t, p = nw_mean_test(a)
    return {"window": [str(j[0].date()), str(j[-1].date()), len(j)],
            "TAA": {**stats(T["ret"]), "turnover per year": float(T["traded"].mean() * 12),
                    "cost per year": float(T["cost"].mean() * 12), "mean ex-ante TE": float(T["te"].mean())},
            "SAA (same band and costs)": {**stats(B["ret"]), "turnover per year": float(B["traded"].mean() * 12)},
            "active": {"mean per year": float(a.mean() * 12), "realised TE": float(a.std() * np.sqrt(12)),
                       "information ratio": float(a.mean() / a.std() * np.sqrt(12)),
                       "NW t": t, "one-sided p": p,
                       "gross mean per year": float((T["gross"] - B["gross"]).mean() * 12)}}


def run(universe, X, L, C, classes, cfg, extra=True):
    u = cfg["universes"][universe]
    is_rate = {a: classes[a] != "equity" for a in X}
    sig = {"momentum": rs.momentum(X), "value": rs.value(X, L, is_rate), "carry": rs.carry(C)}
    ready = sig["momentum"].notna() & sig["value"].notna()
    sig = {k: v.where(ready) for k, v in sig.items()}          # z-scores only across assets that are investable
    costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][classes[a]] for a in X]) / 1e4
    assets = list(X.columns)

    if "saa_weights" in u:
        base = np.array([u["saa_weights"].get(a, 0.0) for a in assets])
        cls_w = {k: sum(base[i] for i, a in enumerate(assets) if classes[a] == k) for k in set(classes.values())}
    else:
        base = None; cls_w = u["class_weights"]

    def saa_fn(inv):
        w = np.zeros(len(assets))
        for k, wk in cls_w.items():
            idx = np.array([classes[a] == k for a in assets]) & inv
            if base is None:
                w[idx] = wk / idx.sum()
            else:
                w[idx] = base[idx] / base[idx].sum() * wk
        return w

    dates = X.loc[u["window"][0]:u["window"][1]].index

    def go(use, only=None):
        Cm = rs.composite(sig, classes, use)
        if only:
            Cm[[a for a in assets if classes[a] != only]] = 0.0
        return simulate(X, Cm, ready, classes, saa_fn, cfg, dates, costs)

    B = simulate(X, None, ready, classes, saa_fn, cfg, dates, costs, zero=True)
    T = go(tuple(cfg["signals"]["use"]))
    res = {"universe": universe, "role": u["role"], "assets": assets, "classes": classes, "main": compare(T, B)}
    if extra:
        res["each signal alone"] = {k: compare(go((k,)), B)["active"] for k in rs.SIGNALS}
        res["one class only"] = {k: compare(go(tuple(cfg["signals"]["use"]), only=k), B)["active"] for k in sorted(set(classes.values()))}
        res["subperiods"] = {}
        for lab, (a, b) in {"before 2000": ("1900", "1999-12-31"), "2000-2014": ("2000", "2014-12-31"),
                            "2015 on": ("2015", "2030")}.items():
            Ts, Bs = T.loc[a:b], B.loc[a:b]
            if len(Ts) > 24:
                res["subperiods"][lab] = compare(Ts, Bs)
    return res, T, B


def main():
    cfg = dm.load_config()
    if "--intl" in sys.argv:
        assert not MARKER.exists(), "the international test was already scored"
        X, L, C, classes = md.intl_universe(); name = "taa_multi_intl"
        res, T, B = run("international_test", X, L, C, classes, cfg)
        m = res["main"]
        res["pass rule"] = "net active mean > 0 with one-sided NW(6) p < 0.05 AND Sharpe(TAA) >= Sharpe(SAA)"
        res["pass"] = bool(m["active"]["mean per year"] > 0 and m["active"]["one-sided p"] < 0.05
                           and m["TAA"]["sharpe"] >= m["SAA (same band and costs)"]["sharpe"])
    else:
        X, L, C, classes = md.us_universe(); name = "taa_multi_us_dev"
        res, T, B = run("us_development", X, L, C, classes, cfg)
    preserve(rc.D / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    T.join(B[["ret"]].rename(columns={"ret": "saa_ret"})).to_csv(preserve(rc.D / f"{name}_months.csv"))
    if "--intl" in sys.argv:
        MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4) if isinstance(x, (float, np.floating)) else str(x)))


if __name__ == "__main__":
    main()
