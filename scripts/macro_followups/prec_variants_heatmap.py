"""Combine the heat-map data files so the page can switch the late-cycle-or-recession probability model (Chloe, 17 Dec 2026).
Every row of the published files is kept; rows with var == "p_rec" gain model = "current", and each variant from
prec_variants.py adds its own p_rec rows with model = <variant>. Rows of the other signals are the published ones.
The 'now' panel row for each variant is computed as indicators_now.py does (history Jan 1992 - Nov 2026, x100).
Usage: python scripts/macro_followups/prec_variants_heatmap.py <published dir> <late_or_recession_monthly.csv> <out dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
PUB, L, OUT = Path(sys.argv[1]), pd.read_csv(sys.argv[2], index_col=0, parse_dates=True), Path(sys.argv[3])
VAR = ROOT / "data/regime_model/macro_crosses_variants"
MODELS = {"pr15_corrected": ("pr15_corrected_h3_macro_only", "Corrected PR15, macro-only, 3 months ahead"),
          "pr15_raw": ("pr15_direct_h3_macro_only", "Raw PR15 direct model, macro-only, 3 months ahead"),
          "rule_out": ("rule_out_h0_macro_only", "Rule-out model, macro-only, current month")}
FILES = {"heatmap_matrix.json": "heatmap_matrix.json", "quintile_matrix.json": "quintile_matrix.json",
         "quintile_cutoffs.json": "quintile_cutoffs.json", "quintile_episodes.json": "quintile_episodes.json",
         "current_exposure.json": "current_exposure.json"}
OUT.mkdir(parents=True, exist_ok=True)
code = [{"label": p.name, "value": p.read_text(), "type": "code", "lang": "python"}
        for p in (Path(__file__), ROOT / "scripts/macro_followups/prec_variants.py")]
for f in FILES:
    pub = json.load(open(PUB / f))
    rows = [dict(r, model="current") if r.get("var") == "p_rec" else r for r in pub["rows"]]
    for mdl in MODELS:
        rows += [dict(r, model=mdl) for r in json.load(open(VAR / mdl / f))["rows"] if r.get("var") == "p_rec"]
    meta = pub.get("meta")
    meta = (meta if isinstance(meta, list) else [{"label": "Published meta", "value": json.dumps(meta)}]) + code + [
        {"label": "Models", "value": "current = as published (8 Dec study, PR15 direct model with market inputs); "
                                     + "; ".join(f"{k} = {v[1]}" for k, v in MODELS.items()) + ". Variant rows are post-hoc."}]
    json.dump({"rows": rows, "meta": meta}, open(OUT / f, "w"), separators=(",", ":"))
    print(f, len(pub["rows"]), "->", len(rows))
# now panel
pub = json.load(open(PUB / "indicators_now.json"))
rows = [dict(r, model="current") if r["var"] == "p_rec" else r for r in pub["rows"]]
base = next(r for r in pub["rows"] if r["var"] == "p_rec")
for mdl, (col, label) in MODELS.items():
    x = (L[col].loc["1992-01-31":"2026-11-30"] * 100).dropna()
    cur = float(x.iloc[-1]); cuts = np.quantile(x.values, [.2, .4, .6, .8]); back = lambda n: float(x.iloc[-1 - n])
    rows.append(dict(base, model=mdl, asof=f"{label}: reading for Nov 2026", date=str(x.index[-1].date()), value=round(cur, 3),
                     pct=round(float((x.values <= cur).mean()), 4), quintile=f"Q{int(np.searchsorted(cuts, cur, side='right')) + 1}",
                     v1=round(back(1), 3), v3=round(back(3), 3), v6=round(back(6), 3), v12=round(back(12), 3),
                     chg1=round(cur - back(1), 3), chg3=round(cur - back(3), 3), chg6=round(cur - back(6), 3), chg12=round(cur - back(12), 3),
                     cuts=json.dumps([round(float(c), 3) for c in cuts]), hist=json.dumps([round(float(z), 3) for z in x.values]),
                     recent=json.dumps([[str(d.date()), round(float(z), 3)] for d, z in x.iloc[-13:].items()]), n=len(x)))
    print(mdl, "now", rows[-1]["value"], rows[-1]["quintile"])
json.dump({"rows": rows, "meta": pub.get("meta", []) + code}, open(OUT / "indicators_now.json", "w"), separators=(",", ":"))
