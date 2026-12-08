"""Step 4, idea 1: fast + slow trend blend, on twelve FRESH developed markets. Pre-registered 8 Dec 2026; scored ONCE.

Data never used in this project's tests: equities (USD, French country files) and 10-year government bonds (local,
hedged via the local 3-month rate) for Austria, Australia, Belgium, Denmark, Finland, Ireland, Netherlands, New Zealand,
Norway, Spain, Sweden, Switzerland (taa_inputs/multi_data.FRESH_COUNTRIES; OECD rates from FRED, coverage checked by date
only). Disclosure: five of these currencies (AUD, NZD, SEK, NOK, CHF) were in the FX test, and USD equity returns contain
currency moves. Emerging-market currencies are kept untouched for a later replication of the FX rule (Chloe, 8 Dec).

SAA: 60/40, equal weight within each class over investable assets, same band, IPS limits and costs as the six-market
test (config_v2.json, international_test). Window: decisions 1980-01 to 2025-11; an asset needs 60 months of history.

Two strategies, both the v2 machinery with no volatility scaling:
    base    the locked overlay: position halved when the 12-month trend is negative (mode "trend")
    blend   1 - 0.25 x [12-month trend < 0] - 0.25 x [3-month trend < 0]: the same deepest cut, reached only when both
            agree; one negative signal trims a quarter (mode "blend"; both lookbacks skip month t)
Why: the overlay protected little in fast falls (2018, 2020, 2022). A 3-month signal reacts sooner; requiring it to
share the cut with the 12-month signal limits extra whipsaw.

PRE-REGISTERED RULES (decided before any return for these countries was computed; only the OECD rate files were
    downloaded, and only their date coverage checked):
    R1 replication of the locked overlay: base max drawdown at least 5pp smaller than the SAA's AND base return gap vs
       SAA >= -0.75%/yr. Pass -> the overlay's evidence now rests on two clean tests.
    R2 adopt the blend: blend max drawdown at least 1pp smaller than base's AND blend return >= base return - 0.25%/yr.
       Pass -> the blend replaces the 12-month-only overlay in a later, separate step. Fail -> the overlay stays as is.
Reported, not decisive: Sharpe; losses Jan-Mar 2020 and Dec 2021-Sep 2022; worst calm 5-year window gap vs SAA (equity
basket never down 20%); turnover; number of investable countries over time.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import taa_v2_backtest as t  # noqa: E402
from taa_inputs import multi_data as md, vol_trend_v2 as v2  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data" / "regime_model"
MARKER = D / "TAA_TREND_BLEND_SCORED"


def dd(r):
    w = np.cumprod(1 + np.asarray(r)); return float(np.min(w / np.maximum.accumulate(w) - 1))


def summ(r, T=None):
    out = {"ann return": float(r.mean() * 12), "ann vol": float(r.std() * np.sqrt(12)),
           "sharpe": float(r.mean() / r.std() * np.sqrt(12)), "max drawdown": dd(r)}
    if T is not None:
        out["turnover per year"] = float(T["traded"].mean() * 12)
    return out


def span(r, a, b):
    return float(np.prod(1 + r.loc[a:b]) - 1)


def main():
    assert not MARKER.exists(), "the trend blend test was already scored"
    cfg = v2.load_config()
    X, _, _, cl = md.country_universe(md.FRESH_COUNTRIES)
    assets = list(X.columns); cw = cfg["universes"]["international_test"]["class_weights"]
    costs = np.r_[[cfg["costs_bp_per_unit_traded"]["value"][cl[a]] for a in assets], 0] / 1e4

    def saa_fn(inv):
        w = np.zeros(len(assets))
        for k, wk in cw.items():
            idx = np.array([cl[a] == k for a in assets]) & inv
            if idx.any():
                w[idx] = wk / idx.sum()
        return w / w.sum()

    dates = X.loc["1980-01-31":"2025-11-30"].index
    sims = {m: t.simulate(X, cl, saa_fn, cfg, dates, costs, m) for m in ("none", "trend", "blend")}
    j = sims["none"].index.intersection(sims["trend"].index).intersection(sims["blend"].index)
    R = {m: s.loc[j, "xs"].copy() for m, s in sims.items()}
    for m in R:
        R[m].index = R[m].index + pd.offsets.MonthEnd(1)       # month the return is earned
    B, T, Bl = R["none"], R["trend"], R["blend"]
    res = {"window (earned)": [str(B.index[0].date()), str(B.index[-1].date()), len(B)],
           "SAA": summ(B), "base": summ(T, sims["trend"].loc[j]), "blend": summ(Bl, sims["blend"].loc[j])}
    gap_base = (T.mean() - B.mean()) * 12
    cut_base = dd(T) - dd(B); cut_blend = dd(Bl) - dd(T); gap_blend = (Bl.mean() - T.mean()) * 12
    res["R1"] = {"base dd cut vs SAA pp": cut_base * 100, "base gap vs SAA %/yr": gap_base * 100,
                 "pass": bool(cut_base >= 0.05 and gap_base >= -0.0075)}
    res["R2"] = {"blend dd cut vs base pp": cut_blend * 100, "blend gap vs base %/yr": gap_blend * 100,
                 "pass": bool(cut_blend >= 0.01 and gap_blend >= -0.0025)}
    res["episodes"] = {lab: {"SAA": span(B, a, b), "base": span(T, a, b), "blend": span(Bl, a, b)}
                       for lab, (a, b) in {"2020 Q1": ("2020-01-31", "2020-03-31"), "2022": ("2021-12-31", "2022-09-30"),
                                           "2008": ("2007-11-30", "2009-02-28"), "2000-02": ("2000-04-30", "2002-09-30")}.items()}
    eq = X[[a for a in assets if cl[a] == "equity"]].mean(axis=1).reindex(B.index)
    worst = {}
    for name, S in (("base", T), ("blend", Bl)):
        w_ = None
        for i in range(60, len(B) + 1):
            e = np.cumprod(1 + eq.iloc[i - 60:i].to_numpy())
            if np.min(e / np.maximum.accumulate(e) - 1) > -0.20:
                g = float((S - B).iloc[i - 60:i].mean() * 12); w_ = g if w_ is None else min(w_, g)
        worst[name] = None if w_ is None else w_ * 100
    res["worst calm 5y gap vs SAA %/yr"] = worst
    inv_eq = X[[a for a in assets if cl[a] == "equity"]].notna().rolling(60).sum().ge(60).sum(axis=1)
    inv_bd = X[[a for a in assets if cl[a] == "govt_bonds"]].notna().rolling(60).sum().ge(60).sum(axis=1)
    res["investable (equity, bonds)"] = {d: [int(inv_eq.loc[d]), int(inv_bd.loc[d])] for d in ("1985-12-31", "1995-12-31", "2005-12-31", "2025-11-30")}
    (D / "taa_trend_blend_test.json").write_text(json.dumps(res, indent=1, default=float))
    pd.DataFrame({"saa": B, "base": T, "blend": Bl}).to_csv(D / "taa_trend_blend_test_months.csv")
    MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
