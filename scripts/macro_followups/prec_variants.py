"""Heat-map data for each choice of late-cycle-or-recession probability (Chloe, 17 Dec 2026). Not pre-registered: the
cross study was pre-registered on the current p_rec; these reruns swap in macro-only probabilities and are post-hoc.

Variants (column p_rec of the study's variables):
    current          as scored on 8 Dec: PR15 direct model with market inputs, P(Late)+P(Rec) at h = 3 (reproduction check)
    pr15_raw         PR15 direct model, macro-only (no yield curve, Baa spread, NFCI), h = 3
    pr15_corrected   PR15 corrected ensemble (0.5 direct + 0.5 persistence, frozen correction), macro-only, h = 3
    rule_out         rule-out model (published labels + recession vote), macro-only, as published, h = 0
Every other input is the study's own 8 Dec data (asset_returns.csv, industry_returns.csv, variables.csv), so only p_rec
changes. For each variant the study (macro_cross_study.main) and the heat-map follow-ups run unchanged, with outputs in
data/regime_model/macro_crosses_variants/<variant>/.
Usage: python scripts/macro_followups/prec_variants.py <late_or_recession_monthly.csv> [variant ...]
"""
import os, sys, json, shutil, runpy
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
SAVED = ROOT / "data/regime_model/macro_crosses_8dec"
COLS = {"pr15_raw": "pr15_direct_h3_macro_only", "pr15_corrected": "pr15_corrected_h3_macro_only", "rule_out": "rule_out_h0_macro_only"}
# split signals (config_recession_definition.json): run with data/regime_model/taa_core/split_signals.csv
COLS.update({"rule_out_late": "rule_out_late_h0", "rule_out_rec": "rule_out_rec_h0"})
COLS.update({"pr15_corrected_late": "pr15_corrected_late_h3", "pr15_corrected_rec": "pr15_corrected_rec_h3",
             "pr15_raw_late": "pr15_raw_late_h3", "pr15_raw_rec": "pr15_raw_rec_h3"})
L = pd.read_csv(sys.argv[1], index_col=0, parse_dates=True)
variants = sys.argv[2:] or ["current", *COLS]

import macro_cross_study as m
R0 = pd.read_csv(SAVED / "asset_returns.csv", index_col=0, parse_dates=True)
I0 = pd.read_csv(SAVED / "industry_returns.csv", index_col=0, parse_dates=True)
V0 = pd.read_csv(SAVED / "variables.csv", index_col=0, parse_dates=True)


def make_V(variant):
    V = V0.copy()
    if variant != "current":
        V["p_rec"] = L[COLS[variant]].reindex(V.index)
    return V


for variant in variants:
    V = make_V(variant)
    m.assets = lambda: R0.copy(); m.industries = lambda: I0.copy(); m.variables = lambda V=V: V.copy()
    m.RNG = np.random.default_rng(20261208)
    work = ROOT / "data/regime_model/macro_crosses"            # follow-ups read and write here
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    m.OUT = work
    sys.argv = ["x", "--force-plumbing"]
    m.main()
    for f in ["quintile_matrix", "quintile_cutoffs", "quintile_episodes", "quintiles_top_crosses", "current_exposure", "export_heatmap"]:
        sys.modules["macro_cross_study"] = m
        runpy.run_path(str(ROOT / "scripts/macro_followups" / f"{f}.py"), run_name="__main__")
    dst = ROOT / "data/regime_model/macro_crosses_variants" / variant
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(work, dst)
    print("==", variant, "done ->", dst, flush=True)
