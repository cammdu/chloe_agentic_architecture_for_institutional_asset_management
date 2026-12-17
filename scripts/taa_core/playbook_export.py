"""Flatten cycle_playbook.json into the dashboard dataset (rows + meta).
Run from the repo root after cycle_playbook.py: python scripts/taa_core/playbook_export.py <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
D = ROOT / "data/regime_model/taa_core"
C = json.loads((ROOT / "taa_inputs/config_cycle_playbook.json").read_text())
SIGS = C["part_B_signals_within_phase"]["signals"]
J = json.loads((D / "cycle_playbook.json").read_text())


def clean(v):
    if v is None:
        return None
    if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
        return None
    return v


A = pd.DataFrame(J["phase_returns"])
S = pd.DataFrame(J["signals"])
W = pd.DataFrame(J["phase_equal_tests"])
rows = []
for _, r in A.iterrows():
    row = {"kind": "cell", "id": f"cell|{r.model}|{r.h}|{r.asset}|{r.phase}", "model": r.model, "h": int(r.h),
           "asset": r.asset, "phase": r.phase, "months": int(r.months), "episodes": int(r.episodes)}
    for k in ("mean", "t_mean", "all_mean", "vs_all", "t_vs_all", "prior", "few_episodes"):
        row[k] = clean(r.get(k))
    s = S[(S.model == r.model) & (S.h == r.h) & (S.asset == r.asset) & (S.phase == r.phase)]
    for _, x in s.iterrows():
        g = x.signal
        row.update({f"{g}_b": clean(x.b), f"{g}_t": clean(x.t), f"{g}_q": clean(x.q), f"{g}_label": x.label,
                    f"{g}_stable": clean(x.stable), f"{g}_h1": clean(x.half1), f"{g}_h2": clean(x.half2), f"{g}_prior": int(x.prior)})
    for g in SIGS:
        w = W[(W.model == r.model) & (W.h == r.h) & (W.asset == r.asset) & (W.signal == g)]
        if len(w):
            row[f"{g}_p_equal"] = clean(float(w.p_equal.iloc[0]))
    rows.append(row)

# signals that 'indicate' (q < 0.10, prior sign or no prior, same sign in both halves) under at least two of the
# three phase definitions, with the same sign under all three
S2 = S[S.asset != "cash"].copy()
S2["ok"] = S2.label.eq("indicates")
for h in C["horizons"]:
    s = S2[S2.h == h]
    b = s.pivot_table(index=["signal", "asset", "phase"], columns="model", values="b")
    ok = s.pivot_table(index=["signal", "asset", "phase"], columns="model", values="ok", aggfunc="max").fillna(False)
    n = ok.sum(axis=1)
    same = np.sign(b).nunique(axis=1) == 1
    for (g, a, p), v in b[(n >= 2) & same].iterrows():
        rows.append({"kind": "cons", "id": f"cons|{h}|{g}|{a}|{p}", "h": h, "signal": g, "asset": a, "phase": p,
                     "n_ok": int(n[(g, a, p)]), "n_models": int(b.shape[1]), "b_raw": clean(v.get("pr15_raw")), "b_corr": clean(v.get("pr15_corrected")),
                     "b_corr_rt": clean(v.get("pr15_corrected_rt")), "b_ro": clean(v.get("rule_out")), "b_hind": clean(v.get("hindsight"))})

cur = J["current"]
for m in ("pr15_raw", "pr15_corrected", "pr15_corrected_rt", "rule_out"):
    rows.append({"kind": "now", "id": f"now|{m}", "model": m, "date": cur[m]["date"], **{f"p_{p}": cur[m][p] for p in C["phase"]["phases"]}})
V = pd.read_csv(ROOT / "data/regime_model/macro_crosses/variables.csv", index_col=0, parse_dates=True)
T0, T1 = pd.Timestamp(C["window"]["first_decision"]), pd.Timestamp(C["window"]["last_decision"])
asof = pd.Timestamp(cur["pr15_raw"]["date"])
for g in SIGS:
    x = V[g].loc[T0:T1]
    v = V[g].loc[:asof].dropna()
    rows.append({"kind": "nowsig", "id": f"nowsig|{g}", "signal": g, "date": str(v.index[-1].date()), "value": float(v.iloc[-1]),
                 "z": float((v.iloc[-1] - x.mean()) / x.std())})
for m, pm in J["phase_months"].items():
    if m.endswith("_episodes"):
        continue
    rows.append({"kind": "months", "id": f"months|{m}", "model": m, **{f"n_{p}": pm[p] for p in pm},
                 **{f"e_{p}": J["phase_months"][m + "_episodes"][p] for p in pm}})

meta = {"title": "Cycle playbook", "source": "scripts/taa_core/cycle_playbook.py; pre-registered in taa_inputs/config_cycle_playbook.json",
        "run": "17 Dec 2026", "window": f"{C['window']['first_decision']} to {C['window']['last_decision']} decision months"}
out = Path(sys.argv[1]) if len(sys.argv) > 1 else D / "playbook_dashboard.json"
out.write_text(json.dumps({"rows": rows, "meta": meta}, separators=(",", ":")))
print("rows", len(rows), "->", out)
