"""Trend overlay + currency sleeve, checked against the PROPOSED IPS criteria (Chloe, 8 Dec 2026). Written before running.

NOT a fresh test: the six-market trend overlay (taa_v2_test_intl.json, trend only) and the FX sleeve (taa_fx_test.json)
were each scored once already on this data. This asks a portfolio question instead: does the combination meet the
proposed IPS criteria (taa_inputs/README.md) over the common window? Nothing is tuned; the one sizing choice is fixed here.

Portfolio (monthly, USD excess returns over cash):
    SAA      six-market 60/40 (UK, Japan, Germany, France, Italy, Canada), same band and costs (taa_v2_backtest, mode none)
    overlay  the same with the 12-month trend cut (mode trend), as scored in taa_v2_test_intl.json "trend only"
    combo    overlay + FX_MULT * FX combined sleeve return (taa_fx_test_months.csv, column ret, already net of costs)
FX_MULT = 0.5: the FX sleeve ran at about 4% realised vol, so 0.5 puts it near 2% a year, inside the IPS 3% tracking-error
limit for risk-adding tilts and leaving room for the rest. Chosen from the FX test's reported vol, not from any combination.
Common window: months present in both series.

Criteria (proposed IPS, written before these results):
    C1 drawdown   max drawdown of combo at least 5pp smaller than the SAA's over the window
    C2 cost       combo ann. return minus SAA >= -0.75%/yr AND Sharpe(combo) >= Sharpe(SAA) - 0.05
    C3 calm years in every 60-month window in which the six-market equity basket never fell 20% from its peak,
                  combo minus SAA >= -1.5%/yr
    C4 risk       realised tracking error of combo vs SAA <= 3% from the FX part, i.e. FX_MULT * FX vol <= 3%
Verdict: meets the proposed IPS if C1-C4 all hold. Reported too: overlay alone, subperiods, 2015 on.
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
FX_MULT = 0.5


def dd(r):
    w = np.cumprod(1 + r.to_numpy()); return float(np.min(w / np.maximum.accumulate(w) - 1))


def summ(r):
    return {"ann return": float(r.mean() * 12), "ann vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(12)), "max drawdown": dd(r)}


def main():
    cfg = v2.load_config()
    X, _, _, classes = md.intl_universe()
    u = cfg["universes"]["international_test"]; assets = list(X.columns)
    costs = np.r_[[cfg["costs_bp_per_unit_traded"]["value"][classes[a]] for a in assets], 0] / 1e4

    def saa_fn(inv):
        w = np.zeros(len(assets))
        for k, wk in u["class_weights"].items():
            idx = np.array([classes[a] == k for a in assets]) & inv
            if idx.any():
                w[idx] = wk / idx.sum()
        return w / w.sum()

    dates = X.loc[u["window"][0]:u["window"][1]].index
    B = t.simulate(X, classes, saa_fn, cfg, dates, costs, "none")["xs"]
    T = t.simulate(X, classes, saa_fn, cfg, dates, costs, "trend")["xs"]
    # simulate indexes by decision month d (return earned in d+1); FX months CSV indexes by the month earned
    B.index = B.index + pd.offsets.MonthEnd(1); T.index = T.index + pd.offsets.MonthEnd(1)
    F = pd.read_csv(D / "taa_fx_test_months.csv", parse_dates=["date"]).set_index("date")["ret"]
    j = B.index.intersection(T.index).intersection(F.index)
    B, T, F = B.loc[j], T.loc[j], F.loc[j]
    C = T + FX_MULT * F
    eq = X[[a for a in assets if classes[a] == "equity"]].mean(axis=1).reindex(j)
    res = {"window": [str(j[0].date()), str(j[-1].date()), len(j)], "FX_MULT": FX_MULT,
           "SAA": summ(B), "overlay": summ(T), "combo": summ(C), "FX part": summ(FX_MULT * F)}
    c1 = res["combo"]["max drawdown"] - res["SAA"]["max drawdown"]
    gap = (C - B).mean() * 12
    worst, nwin = None, 0
    for i in range(60, len(j) + 1):
        e = np.cumprod(1 + eq.iloc[i - 60:i].to_numpy())
        if np.min(e / np.maximum.accumulate(e) - 1) > -0.20:
            nwin += 1; g = float((C - B).iloc[i - 60:i].mean() * 12)
            worst = g if worst is None else min(worst, g)
    te_fx = float((FX_MULT * F).std() * np.sqrt(12))
    res["criteria"] = {
        "C1 drawdown cut (pp, need >= 5)": c1 * 100, "C1": bool(c1 >= 0.05),
        "C2 return vs SAA (%/yr, need >= -0.75)": gap * 100,
        "C2 Sharpe gap (need >= -0.05)": res["combo"]["sharpe"] - res["SAA"]["sharpe"],
        "C2": bool(gap >= -0.0075 and res["combo"]["sharpe"] >= res["SAA"]["sharpe"] - 0.05),
        "C3 calm 5-year windows": nwin, "C3 worst calm-window gap (%/yr, need >= -1.5)": None if worst is None else worst * 100,
        "C3": bool(worst is None or worst >= -0.015),
        "C4 FX tracking error (%, need <= 3)": te_fx * 100, "C4": bool(te_fx <= 0.03),
        "realised TE of combo vs SAA (%)": float((C - B).std() * np.sqrt(12) * 100)}
    res["meets proposed IPS"] = all(res["criteria"][k] for k in ("C1", "C2", "C3", "C4"))
    res["subperiods"] = {lab: {"SAA": summ(B.loc[a:b]), "overlay": summ(T.loc[a:b]), "combo": summ(C.loc[a:b])}
                         for lab, (a, b) in {"before 2000": ("1900", "1999-12-31"), "2000-2014": ("2000", "2014-12-31"),
                                             "2015 on": ("2015", "2030")}.items()}
    (D / "taa_combo_check.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame({"saa": B, "overlay": T, "fx": F, "combo": C}).to_csv(D / "taa_combo_check_months.csv")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
