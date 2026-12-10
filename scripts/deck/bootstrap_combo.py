"""Paired stationary block bootstrap of the portfolio comparison on the deck (Chloe, 10 Dec 2026).

Portfolios (aligned monthly net returns over cash, indexed by the month earned):
    saa           strategic 60/40 (US, or the six-market 60/40 in USD)
    fx            60/40 + FX sleeve at half size
    overlay       60/40 with the 12-month trend overlay
    full          trend overlay + FX sleeve                       <- PRIMARY: full vs saa
    overlay_live  60/40 with the vol + trend overlay (the version in the live log)
    full_live     vol + trend overlay + FX sleeve
Bootstrap: Politis-Romano stationary bootstrap, geometric blocks with mean length L in (3, 6, 12), B = 10,000. Whole monthly
return VECTORS are resampled jointly (one index draw per replicate shared by all portfolios), which keeps their
cross-dependence. Statistics per replicate: annualised Sharpe, max drawdown, 5% expected shortfall (mean of the worst
ceil(5% n) months); differences are strategy minus saa (positive = better for all three, since drawdown and ES are negative).
Inference:
    fixed strategy     each comparison as if it were the only one, specified in advance. 95% percentile CI; one-sided
                       p for H0: dSharpe <= 0 from the null-centred bootstrap, p = (1 + #{d* - d >= d}) / (B + 1).
    selection adjusted Romano-Wolf step-down over the family of every variant compared with saa here (5 per market),
                       studentised with the bootstrap s.e.; and once more over both markets jointly (10 hypotheses) on
                       their common window, resampling all twelve series together. This adjusts for picking the best
                       variant among those listed, NOT for research choices made before them (signal design, sizes).
Seeded; cached data only.

    python scripts/deck/bootstrap_combo.py  ->  data/regime_model/bootstrap_combo.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["x"]
import regime_money_test as mt  # noqa: E402
import taa_v2_backtest as vb  # noqa: E402
from taa_inputs import multi_data as md, vol_trend_v2 as v2  # noqa: E402

B, LS, SEED, FXM = 10_000, (3, 6, 12), 20261210, 0.5
D = ROOT / "data/regime_model"
VAR = ["fx", "overlay", "full", "overlay_live", "full_live"]


def series():
    cfg = v2.load_config()
    F = pd.read_csv(D / "taa_fx_test_months.csv", parse_dates=["date"]).set_index("date")["ret"]
    F.index = F.index + pd.offsets.MonthEnd(0)
    out = {}
    # US 60/40
    R = mt.returns()
    A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
    X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
    cl = {"equity": "equity", "treasury_10y": "rates"}
    w0 = cfg["universes"]["live_us_2asset"]["saa_weights"]
    fn = lambda inv: np.array([w0["equity"], w0["treasury_10y"]])
    c = np.array([cfg["costs_bp_per_unit_traded"]["value"][k] for k in cl.values()] + [0]) / 1e4
    out["us"] = {m: vb.simulate(X, cl, fn, cfg, X.loc["1973-01-31":].index, c, m)["xs"] for m in ("none", "trend", "both")}
    # six markets (as taa_combo_check.py)
    X6, _, _, cl6 = md.intl_universe(); u = cfg["universes"]["international_test"]; assets = list(X6.columns)
    c6 = np.r_[[cfg["costs_bp_per_unit_traded"]["value"][cl6[a]] for a in assets], 0] / 1e4

    def fn6(inv):
        w = np.zeros(len(assets))
        for k, wk in u["class_weights"].items():
            ix = np.array([cl6[a] == k for a in assets]) & inv
            if ix.any():
                w[ix] = wk / ix.sum()
        return w / w.sum()
    d6 = X6.loc[u["window"][0]:u["window"][1]].index
    out["six"] = {m: vb.simulate(X6, cl6, fn6, cfg, d6, c6, m)["xs"] for m in ("none", "trend", "both")}
    frames = {}
    for mk, S in out.items():
        S = {k: v.set_axis(v.index + pd.offsets.MonthEnd(1)) for k, v in S.items()}   # decision month -> month earned
        j = S["none"].index.intersection(S["trend"].index).intersection(S["both"].index).intersection(F.index)
        frames[mk] = pd.DataFrame({"saa": S["none"], "fx": S["none"] + FXM * F, "overlay": S["trend"], "full": S["trend"] + FXM * F,
                                   "overlay_live": S["both"], "full_live": S["both"] + FXM * F}).loc[j]
    return frames


def stat_arrays(Y):
    """Y: (reps, n, k) -> Sharpe, max drawdown, ES5, each (reps, k)."""
    mu, sd = Y.mean(1), Y.std(1, ddof=1)
    sr = mu / sd * math.sqrt(12)
    w = np.cumprod(1 + Y, axis=1)
    mdd = (w / np.maximum.accumulate(w, axis=1) - 1).min(1)
    k = math.ceil(0.05 * Y.shape[1])
    es = np.sort(Y, axis=1)[:, :k, :].mean(1)
    return sr, mdd, es


def sb_indices(rng, n, L, reps):
    p = 1.0 / L
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, reps)
    new = rng.random((reps, n)) < p; starts = rng.integers(0, n, (reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot(Yfull, L, rng, chunk=1000):
    n = Yfull.shape[0]; outs = [[], [], []]
    for s in range(0, B, chunk):
        ix = sb_indices(rng, n, L, min(chunk, B - s))
        for o, a in zip(outs, stat_arrays(Yfull[ix])):
            o.append(a)
    return [np.concatenate(o) for o in outs]


def romano_wolf(d_hat, d_star):
    """Step-down adjusted one-sided p-values. d_hat (k,), d_star (B, k). Studentised with the bootstrap s.e."""
    se = d_star.std(0, ddof=1); t = d_hat / se; tc = (d_star - d_hat) / se
    order = np.argsort(-t); p_adj = np.empty_like(t); prev = 0.0
    for r, j in enumerate(order):
        rest = order[r:]
        mx = tc[:, rest].max(1)
        p = (1 + (mx >= t[j]).sum()) / (len(mx) + 1)
        prev = max(prev, p); p_adj[j] = prev
    return p_adj


def analyse(frame, L, rng, cols):
    Y = frame[cols].to_numpy()
    sr0, mdd0, es0 = stat_arrays(Y[None])
    srb, mddb, esb = boot(Y, L, rng)
    base = cols.index("saa"); res = {}
    dS_hat = np.array([sr0[0, cols.index(v)] - sr0[0, base] for v in VAR])
    dS_star = np.stack([srb[:, cols.index(v)] - srb[:, base] for v in VAR], 1)
    rw = romano_wolf(dS_hat, dS_star)
    for i, v in enumerate(VAR):
        j = cols.index(v); r = {}
        for nm, h, b in (("sharpe", sr0, srb), ("max_drawdown", mdd0, mddb), ("es5", es0, esb)):
            dh = float(h[0, j] - h[0, base]); ds = b[:, j] - b[:, base]
            r[nm] = {"strategy": float(h[0, j]), "saa": float(h[0, base]), "diff": dh,
                     "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]}
            if nm == "sharpe":
                r[nm]["p_one_sided_fixed"] = float((1 + ((ds - dh) >= dh).sum()) / (B + 1))
                r[nm]["p_one_sided_romano_wolf"] = float(rw[i])
        res[v] = r
    return res, dS_hat, dS_star


def main():
    frames = series()
    for mk, f in frames.items():
        f.to_csv(D / f"bootstrap_input_{mk}.csv")
    out = {"B": B, "seed": SEED, "fx_mult": FXM, "variants": VAR, "primary": "full vs saa",
           "windows": {mk: [str(f.index[0].date()), str(f.index[-1].date()), len(f)] for mk, f in frames.items()}, "results": {}}
    cols = ["saa"] + VAR
    joint = frames["us"].join(frames["six"], lsuffix="_us", rsuffix="_six", how="inner")
    out["windows"]["joint"] = [str(joint.index[0].date()), str(joint.index[-1].date()), len(joint)]
    for L in LS:
        out["results"][str(L)] = {}
        for mk, f in frames.items():
            rng = np.random.default_rng([SEED, L, 0 if mk == "us" else 1])
            out["results"][str(L)][mk], _, _ = analyse(f, L, rng, cols)
        # both markets as one family of 10 (common window, all 12 series resampled together)
        rng = np.random.default_rng([SEED, L, 2])
        jc = [f"{c}_{m}" for m in ("us", "six") for c in cols]
        Y = joint[jc].to_numpy(); sr0 = stat_arrays(Y[None])[0][0]; srb = boot(Y, L, rng)[0]
        hyp = [(m, v) for m in ("us", "six") for v in VAR]
        dh = np.array([sr0[jc.index(f"{v}_{m}")] - sr0[jc.index(f"saa_{m}")] for m, v in hyp])
        dsb = np.stack([srb[:, jc.index(f"{v}_{m}")] - srb[:, jc.index(f"saa_{m}")] for m, v in hyp], 1)
        p = romano_wolf(dh, dsb)
        out["results"][str(L)]["joint_family"] = {f"{m}:{v}": {"diff": float(d), "p_romano_wolf": float(q)} for (m, v), d, q in zip(hyp, dh, p)}
        print("L", L, "done", flush=True)
    (D / "bootstrap_combo.json").write_text(json.dumps(out, indent=1))
    for L in LS:
        for mk in ("us", "six"):
            r = out["results"][str(L)][mk]
            print(f"L={L:2d} {mk:3s}", " | ".join(f"{v}: dSR {r[v]['sharpe']['diff']:+.3f} [{r[v]['sharpe']['ci95'][0]:+.3f},{r[v]['sharpe']['ci95'][1]:+.3f}] "
                                               f"p {r[v]['sharpe']['p_one_sided_fixed']:.3f} RW {r[v]['sharpe']['p_one_sided_romano_wolf']:.3f}" for v in VAR))
        print("joint", {k: round(v["p_romano_wolf"], 3) for k, v in out["results"][str(L)]["joint_family"].items()})


if __name__ == "__main__":
    main()
