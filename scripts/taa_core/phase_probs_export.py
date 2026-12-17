"""Export real-time phase probabilities of the macro-only regime models for the core TAA test.
Run from the repo root: python scripts/taa_core/phase_probs_export.py
Writes data/regime_model/taa_core/phase_probs.csv with columns <model>|<phase>|h<h>.
PR15: same construction as the 17 Dec macro-only scoring (walk-forward dev 1992-2014 + holdout 2015-2026,
frozen correction fitted once on the dev ensemble). Rule-out: macro-only, as published (ALFRED vintages)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path.cwd(); sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from regime_calibrate_cycle import ensemble_inputs
import regime_compare_cycle as rc
from regime_model import answer_keys as ak, calibration as cal
from regime_model.pit_data import PointInTimeStore

H = (0, 3); R4 = ["Recovery", "Expansion", "Late-cycle", "Recession"]
D = ROOT / "data/regime_model"
store = PointInTimeStore(cache_dir=D / "pit", api_key="unused", max_age_days=1e7)
key = ak.cycle_key(*[store.as_of(s, pd.Timestamp("2026-12-04")) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
key.index = pd.to_datetime(key.index) + pd.offsets.MonthEnd(0)

def pr15_macro():
    out = {}
    for part, f in (("dev", "eval_cycle_dev_realtime_macro.csv"), ("hold", "holdout_cycle_direct_macro.csv")):
        idx, P, b = ensemble_inputs(D / f, store)
        raw = pd.read_csv(D / f, index_col=0, parse_dates=True)
        out[part] = dict(idx=idx, ens=P, direct={h: rc.probs(raw, h) for h in H})
    dv = out["dev"]
    Y = {h: np.array([ak.PHASES.index(key[t]) for t in (dv["idx"] + pd.offsets.MonthEnd(h) if h else dv["idx"])]) for h in (0, 1, 3)}
    th = cal.fit(np.vstack([dv["ens"][h] for h in (0, 1, 3)]), np.concatenate([Y[h] for h in (0, 1, 3)]))
    res = {}
    for kind in ("direct", "corr"):
        for h in H:
            parts = []
            for part in ("dev", "hold"):
                o = out[part]
                P = cal.apply(o["ens"][h], th) if kind == "corr" else o["direct"][h]
                parts.append(pd.DataFrame(P, index=o["idx"], columns=ak.PHASES)[R4])
            res[(kind, h)] = pd.concat(parts).groupby(level=0).last().sort_index()
    return res

cols = {}
for (kind, h), F in pr15_macro().items():
    name = "pr15_corrected" if kind == "corr" else "pr15_raw"
    for ph in R4: cols[f"{name}|{ph}|h{h}"] = F[ph]
ro = pd.read_csv(D / "rule_out_realtime.csv", header=[0, 1], index_col=0, parse_dates=True)["macro_only_realtime"][R4]
ro = ro.clip(lower=0.002); ro = ro.div(ro.sum(axis=1), axis=0)
for ph in R4: cols[f"rule_out|{ph}|h0"] = ro[ph]
out = pd.DataFrame(cols).sort_index()
(D / "taa_core").mkdir(exist_ok=True)
out.round(6).to_csv(D / "taa_core/phase_probs.csv")
print(out.dropna(how="all").index.min(), out.index.max(), out.shape)
