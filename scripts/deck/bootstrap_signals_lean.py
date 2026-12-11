"""Paired stationary block bootstrap for the signal lean on top of overlay + currencies (deck slides 26, 28, 29).
Same method and seed as scripts/deck/bootstrap_combo.py (B = 10,000, mean block 3/6/12 months, joint resampling of the
monthly return vectors). Comparisons on the window where the signals have a sized record (from Feb 2006):
    full+lean vs full   gain from the signals on top
    full+lean vs saa    everything vs the 60/40
Lean as in scripts/deck/signals_lean_on_top.py. No selection adjustment is possible for the pair choice (made after seeing
the main study's results), so the p-values are fixed-strategy and flatter the signals.
"""
import sys, json, math, numpy as np, pandas as pd
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(0, 'scripts/deck'); sys.argv = ['x']
import bootstrap_combo as bc
src = open('scripts/macro_followups/tilt_test.py').read(); src = src[:src.index("pstat = {}")]
g = {'__file__': 'scripts/macro_followups/tilt_test.py'}; exec(src, g); port = g['port']
vol = port['static'].rolling(36, min_periods=24).std().shift(1) * np.sqrt(12); sc = (0.05 / vol).clip(upper=5)
LEAN = ((port['tilt'] - port['static']) * sc).dropna() * 0.4; LEAN.index = LEAN.index + pd.offsets.MonthEnd(0)
frames = bc.series(); out = {}
for mk, df in frames.items():
    j = df.index.intersection(LEAN.index); df = df.loc[j].copy(); df["full_lean"] = df["full"] + LEAN.loc[j]
    Y = df[["saa", "full", "full_lean"]].to_numpy()
    sr0, _, es0 = bc.stat_arrays(Y[None])
    res = {"window": [str(j[0].date()), str(j[-1].date()), len(j)], "sharpe": dict(zip(["saa", "full", "full_lean"], map(float, sr0[0])))}
    for L in bc.LS:
        rng = np.random.default_rng(bc.SEED + L)
        sr, mdd, es = bc.boot(Y, L, rng)
        for name, a, b in (("lean_vs_full", 2, 1), ("all_vs_saa", 2, 0)):
            d_hat = sr0[0, a] - sr0[0, b]; d = sr[:, a] - sr[:, b]
            p = (1 + ((d - d_hat) >= d_hat).sum()) / (len(d) + 1)
            e_hat = (es0[0, a] - es0[0, b]) * 100; e = (es[:, a] - es[:, b]) * 100
            res[f"{name} L{L}"] = {"d_sharpe": float(d_hat), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": float(p),
                                   "d_es_pp": float(e_hat), "es_ci": [float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))]}
    out[mk] = res
json.dump(out, open('data/regime_model/bootstrap_signals_lean.json', 'w'), indent=1)
for mk, r in out.items():
    print(mk, r["window"], {k: round(v, 3) for k, v in r["sharpe"].items()})
    for k, v in r.items():
        if k.startswith(("lean", "all")): print("  ", k, round(v["d_sharpe"], 3), [round(x, 3) for x in v["ci"]], "p", round(v["p"], 4), "ES", round(v["d_es_pp"], 2), [round(x, 2) for x in v["es_ci"]])
