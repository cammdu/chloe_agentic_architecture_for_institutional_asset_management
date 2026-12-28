"""'Markets move first' (Chloe, 17 Dec 2026): descriptive evidence that asset prices lead the macro phase call.
Run from the repo root after cycle_playbook.py: python scripts/taa_core/markets_first.py <out.json>
1. Lead-lag: corr(P(Recession) at t, monthly excess return at t + k), k = -12..12, 1992-2026;
   95% bands from a moving-block bootstrap of the paired series (block 24 months, 2000 draws).
2. Event study: cumulative excess return from 12 months before to 12 months after each event, rebased to 0 at the
   event month. Events: first month a model's top phase is Recession after 12 months without; NBER peaks; NBER troughs.
3. Inflation-direction slope by phase with 95% intervals, from cycle_playbook.json (no new estimation).
In-sample and descriptive; no decision rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
D = ROOT / "data/regime_model"
T0, T1 = pd.Timestamp("1992-01-31"), pd.Timestamp("2026-09-30")
K = 12
RNG = np.random.default_rng(20261217)
PH = ["Recovery", "Expansion", "Late-cycle", "Recession"]
MODELS = ["pr15_corrected", "pr15_raw", "rule_out"]
NBER_PEAKS = ["2001-03-31", "2007-12-31", "2020-02-29"]
NBER_TROUGHS = ["2001-11-30", "2009-06-30", "2020-04-30"]

R = pd.read_csv(D / "macro_crosses/asset_returns.csv", index_col=0, parse_dates=True)
SER = {"us_eq": R["us_eq"] - R["cash"], "baa": R["baa"] - R["ust10"]}
SER_NAMES = {"us_eq": "US equities over cash", "baa": "Baa over 10y Treasuries"}
P = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)


def block_boot_corr(x, y, block=24, draws=2000):
    n = len(x); nb = int(np.ceil(n / block)); out = np.empty(draws)
    for i in range(draws):
        starts = RNG.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        out[i] = np.corrcoef(x[idx], y[idx])[0, 1]
    return np.percentile(out, [2.5, 97.5])


rows = []
idx = pd.date_range(T0, T1, freq="ME")
for m in MODELS:
    x = P[f"{m}|Recession|h0"].reindex(idx)
    for s, r in SER.items():
        for k in range(-K, K + 1):
            y = r.shift(-k).reindex(idx)
            ok = x.notna() & y.notna()
            c = float(np.corrcoef(x[ok], y[ok])[0, 1])
            lo, hi = block_boot_corr(x[ok].values, y[ok].values)
            rows.append({"kind": "lag", "id": f"lag|{m}|{s}|{k}", "model": m, "series": s, "k": k, "corr": c,
                         "lo": float(lo), "hi": float(hi), "n": int(ok.sum())})


def events_for(m):
    top = P[[f"{m}|{p}|h0" for p in PH]].dropna()
    top.columns = PH
    t = top.idxmax(axis=1).loc[T0:T1]
    ev, last = [], None
    for d, ph in t.items():
        if ph == "Recession":
            prev = t.loc[d - pd.DateOffset(months=12):d - pd.offsets.MonthEnd(1)]
            if (prev != "Recession").all() and d >= pd.Timestamp("1993-01-31"):
                ev.append(d)
    return ev


EVENTS = {f"call_{m}": events_for(m) for m in MODELS}
EVENTS["nber_peak"] = [pd.Timestamp(x) for x in NBER_PEAKS]
EVENTS["nber_trough"] = [pd.Timestamp(x) for x in NBER_TROUGHS]
for e, dates in EVENTS.items():
    for s, r in SER.items():
        lr = np.log1p(r)
        paths = []
        for d in dates:
            pos = lr.index.get_indexer([d])[0]
            if pos < K or pos + K >= len(lr):
                continue
            seg = lr.iloc[pos - K:pos + K + 1].values
            cum = np.cumsum(seg) - np.cumsum(seg)[K]  # 0 at the event month (return of the event month itself included up to 0)
            if np.isnan(cum).any():
                continue
            paths.append(cum)
            for j, k in enumerate(range(-K, K + 1)):
                rows.append({"kind": "ev", "id": f"ev|{e}|{s}|{d.date()}|{k}", "event": e, "series": s,
                             "date": str(d.date()), "k": k, "cum": float(np.expm1(cum[j]))})
        if paths:
            A = np.array(paths)
            for j, k in enumerate(range(-K, K + 1)):
                rows.append({"kind": "evmean", "id": f"evmean|{e}|{s}|{k}", "event": e, "series": s, "k": k,
                             "cum": float(np.expm1(A[:, j].mean())), "n": len(paths)})
    rows.append({"kind": "evlist", "id": f"evlist|{e}", "event": e, "dates": ", ".join(str(d.date())[:7] for d in dates)})

J = json.loads((D / "taa_core/cycle_playbook.json").read_text())
S = pd.DataFrame(J["signals"])
S = S[(S.signal == "infl_dir")]
for _, r in S.iterrows():
    se = abs(r.b / r.t) if r.t else np.nan
    rows.append({"kind": "coef", "id": f"coef|{r.model}|{r.h}|{r.asset}|{r.phase}", "model": r.model, "h": int(r.h),
                 "asset": r.asset, "phase": r.phase, "b": float(r.b), "lo": float(r.b - 1.96 * se), "hi": float(r.b + 1.96 * se),
                 "q": float(r.q), "label": r.label, "months": int(r.months)})

out = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "taa_core/markets_first.json"
out.write_text(json.dumps({"rows": rows, "meta": {"title": "Markets move first", "run": "17 Dec 2026",
                                                  "events": {k: [str(d.date()) for d in v] for k, v in EVENTS.items()}}},
                          separators=(",", ":"), default=lambda o: None))
print("rows", len(rows), {k: [str(d.date()) for d in v] for k, v in EVENTS.items()})
