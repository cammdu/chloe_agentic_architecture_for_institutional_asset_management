"""Robustness report for the trend overlay + FX sleeve (Chloe, 8 Dec 2026). Written and committed BEFORE running.

Purpose: stress the combination checked in taa_combo_check.py, not optimise it. Nothing here is chosen from its results:
no variant replaces the base settings, whatever it shows. All data are already spent (six markets, G10 FX 1984-2025),
so this measures fragility, it is not a new test of edge.

Base: six-market 60/40 with the v2 trend-only overlay (12-month lookback, position halved in a downtrend, IPS limits)
plus 0.5 x the FX sleeve (carry + 12-month momentum, 5bp). Common window Feb 1984 to Dec 2025, as in the combo check.

Variants (each changes one thing; the overlay grid changes two):
    overlay grid   lookback 9 / 12 / 15 months  x  downtrend position kept 0.33 / 0.5 / 0.67   (9 cases)
    overlay costs  2x trading costs (SAA run with 2x costs too)
    FX momentum    9 / 15-month lookback
    FX costs       2x (10bp)
    FX leave-one-out   each of the nine currencies dropped in turn
    FX size        0.375 / 0.625 x the sleeve (about 1.5% / 2.5% vol)

PRE-REGISTERED PASS BAR ("robust" only if all three hold):
    P1  every overlay variant, combined with the base FX sleeve, meets C1 (max drawdown at least 5pp smaller than the
        SAA's) and C2 (return gap vs SAA >= -0.75%/yr and Sharpe >= SAA - 0.05)
    P2  every FX variant (momentum 9/15, 2x costs, leave-one-out) has a positive net mean return over the window
    P3  both FX size variants, with the base overlay, meet C1 and C2
Reported, not decisive:
    episodes   every SAA drawdown deeper than 15%: peak, trough, depth, and the overlay's and combo's loss over the same span
    bootstrap  stationary-block bootstrap of the monthly (SAA, combo) pairs, mean block 12 months, 2000 draws, seed 20261208:
               share of draws with drawdown cut >= 5pp, share with return gap >= -0.75%/yr, 5th-95th percentiles
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import taa_v2_backtest as t  # noqa: E402
from taa_inputs import fx, multi_data as md, vol_trend_v2 as v2  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data" / "regime_model"
FX_MULT = 0.5
SEED = 20261208


def dd(r):
    w = np.cumprod(1 + np.asarray(r)); return float(np.min(w / np.maximum.accumulate(w) - 1))


def sharpe(r):
    return float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(12))


def crit(C, B):
    cut = dd(C) - dd(B); gap = (np.mean(C) - np.mean(B)) * 12; sg = sharpe(C) - sharpe(B)
    return {"dd cut pp": cut * 100, "gap %/yr": gap * 100, "sharpe gap": sg,
            "C1": bool(cut >= 0.05), "C2": bool(gap >= -0.0075 and sg >= -0.05)}


class Overlay:
    def __init__(self):
        self.cfg = v2.load_config()
        self.X, _, _, self.cl = md.intl_universe()
        self.assets = list(self.X.columns)
        u = self.cfg["universes"]["international_test"]; self.cw = u["class_weights"]
        self.dates = self.X.loc[u["window"][0]:u["window"][1]].index

    def saa_fn(self, inv):
        w = np.zeros(len(self.assets))
        for k, wk in self.cw.items():
            idx = np.array([self.cl[a] == k for a in self.assets]) & inv
            if idx.any():
                w[idx] = wk / idx.sum()
        return w / w.sum()

    def run(self, mode, months=12, keep=0.5, cost_mult=1.0):
        v2.TREND_MONTHS, v2.TREND_CUT = months, keep
        costs = np.r_[[self.cfg["costs_bp_per_unit_traded"]["value"][self.cl[a]] for a in self.assets], 0] / 1e4 * cost_mult
        try:
            s = t.simulate(self.X, self.cl, self.saa_fn, self.cfg, self.dates, costs, mode)["xs"]
        finally:
            v2.TREND_MONTHS, v2.TREND_CUT = 12, 0.5
        s.index = s.index + pd.offsets.MonthEnd(1)          # index by the month the return is earned
        return s


def fx_run(cfg, drop=None):
    S, R, us = fx.load(cfg)
    if drop:
        S, R = S.drop(columns=drop), R.drop(columns=drop)
    x = fx.excess_returns(S, R, us); c, m = fx.signals(x, R, us, cfg["momentum_months"])
    return fx.backtest(x, c, m, cfg)["ret"]


def episodes(B, T, C, depth=-0.15):
    w = np.cumprod(1 + B.to_numpy()); peak = np.maximum.accumulate(w); out = []; i = 0
    while i < len(w):
        if w[i] / peak[i] - 1 < depth:
            p = int(np.where(w[:i + 1] == peak[i])[0][-1]); j = i
            while j < len(w) and w[j] < peak[i]:
                j += 1
            tr = p + int(np.argmin(w[p:j]))
            span = slice(p + 1, tr + 1)
            out.append({"peak": str(B.index[p].date()), "trough": str(B.index[tr].date()),
                        "SAA %": (np.prod(1 + B.iloc[span]) - 1) * 100, "overlay %": (np.prod(1 + T.iloc[span]) - 1) * 100,
                        "combo %": (np.prod(1 + C.iloc[span]) - 1) * 100})
            i = j
        else:
            i += 1
    return out


def bootstrap(B, C, n=2000, block=12):
    rng = np.random.default_rng(SEED); N = len(B); b, c = B.to_numpy(), C.to_numpy(); cuts, gaps = [], []
    for _ in range(n):
        idx = []; k = rng.integers(N)
        while len(idx) < N:
            idx.append(k); k = (k + 1) % N if rng.random() > 1 / block else rng.integers(N)
        bb, cc = b[idx], c[idx]
        cuts.append(dd(cc) - dd(bb)); gaps.append((cc.mean() - bb.mean()) * 12)
    cuts, gaps = np.array(cuts), np.array(gaps)
    return {"share dd cut >= 5pp": float((cuts >= 0.05).mean()), "share gap >= -0.75%": float((gaps >= -0.0075).mean()),
            "dd cut pp 5/50/95": (np.percentile(cuts, [5, 50, 95]) * 100).tolist(),
            "gap %/yr 5/50/95": (np.percentile(gaps, [5, 50, 95]) * 100).tolist()}


def main():
    O = Overlay(); base_fx_cfg = fx.load_config()
    F = fx_run(base_fx_cfg)
    B = O.run("none"); T = O.run("trend")
    j = B.index.intersection(T.index).intersection(F.index)
    al = lambda s: s.reindex(j)
    B, T, F = al(B), al(T), al(F)
    res = {"window": [str(j[0].date()), str(j[-1].date()), len(j)], "base": crit(T + FX_MULT * F, B)}
    p1 = {}
    for m in (9, 12, 15):
        for keep in (0.33, 0.5, 0.67):
            p1[f"lookback {m}, keep {keep}"] = crit(al(O.run("trend", m, keep)) + FX_MULT * F, B)
    B2 = al(O.run("none", cost_mult=2)); p1["2x costs"] = crit(al(O.run("trend", cost_mult=2)) + FX_MULT * F, B2)
    p2 = {}
    for m in (9, 15):
        c = copy.deepcopy(base_fx_cfg); c["momentum_months"] = m; r = fx_run(c); p2[f"momentum {m}"] = r.mean() * 12 * 100
    c = copy.deepcopy(base_fx_cfg); c["costs_bp_per_unit_traded"]["value"] *= 2; p2["2x costs"] = fx_run(c).mean() * 12 * 100
    for cur in base_fx_cfg["currencies"]:
        p2[f"without {cur}"] = fx_run(base_fx_cfg, drop=cur).mean() * 12 * 100
    p3 = {f"FX x{k}": crit(T + k * F, B) for k in (0.375, 0.625)}
    res["P1 overlay variants"] = p1; res["P2 FX variants (net mean %/yr)"] = p2; res["P3 FX size"] = p3
    res["P1"] = all(v["C1"] and v["C2"] for v in p1.values())
    res["P2"] = all(v > 0 for v in p2.values())
    res["P3"] = all(v["C1"] and v["C2"] for v in p3.values())
    res["robust"] = res["P1"] and res["P2"] and res["P3"]
    C = T + FX_MULT * F
    res["episodes (SAA drawdowns > 15%)"] = episodes(B, T, C)
    res["bootstrap"] = bootstrap(B, C)
    (D / "taa_robustness.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
