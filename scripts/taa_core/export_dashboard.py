"""Flatten data/regime_model/taa_core/taa_core.json into one row list for the heat map's 'Core TAA crosses' tab.
Run from the repo root: python scripts/taa_core/export_dashboard.py <out.json>"""
import json, sys
from pathlib import Path
ROOT = Path.cwd(); D = ROOT / "data/regime_model/taa_core"
o = json.load(open(D / "taa_core.json"))
PH = ["Recovery", "Expansion", "Late-cycle", "Recession"]
r4 = lambda x: None if x is None else round(x, 4)
rows = []
grid = {}
for r in o["phase"]:
    k = f"grid|{r['model']}|{r['h']}|{r['cross']}"
    g = grid.setdefault(k, dict(id=k, kind="grid", model=r["model"], h=r["h"], cross=r["cross"], mean_all=r4(r["mean_all"])))
    p = r["phase"]
    g.update({f"dev_{p}": r4(r["dev"]), f"p_{p}": r4(r["p_rot"]), f"t_{p}": round(r["nw_t"], 2), f"prior_{p}": r["prior"],
              f"mean_{p}": r4(r["mean_phase"]), f"share_{p}": r4(r["share"])})
for c in o["phase_cross"]:
    grid[f"grid|{c['model']}|{c['h']}|{c['cross']}"].update(p_phase=r4(c["p_rot"]), p_phase_holm=r4(c["p_holm"]))
rows += list(grid.values())
for a in o["phase_alignment"]:
    rows.append(dict(id=f"palign|{a['model']}|{a['h']}", kind="palign", model=a["model"], h=a["h"], score=r4(a["A"]), p=r4(a["p_rot"]),
                     hits=a["hits"], cells=a["cells"], n=a["n"], first=a["first"], last=a["last"], shifts=a["shifts"]))
for g in o["gap"]:
    rows.append(dict(id=f"gap|{g['h']}|{g['cross']}", kind="gap", h=g["h"], cross=g["cross"], prior=g["prior"], beta=r4(g["beta"]), t=round(g["nw_t"], 2),
                     p=r4(g["p_rot"]), p_holm=r4(g["p_holm"]), oos_r2=r4(g["oos_r2"]), cw_p=r4(g["cw_p"]),
                     beta_macro=r4(g["beta_macro"]), beta_market=r4(g["beta_market"])))
for a in o["gap_alignment"]:
    rows.append(dict(id=f"galign|{a['h']}", kind="galign", h=a["h"], score=r4(a["A"]), p=r4(a["p_rot"]), hits=a["hits"], crosses=a["crosses"],
                     mean_oos_r2=r4(a["mean_oos_r2"]), n=a["n"], first=a["first"], last=a["last"]))
for s in o["series"]:
    rows.append(dict(id=f"ser|{s['date']}", kind="series", date=s["date"], macro=s["macro"], market=s["market"], gap=s["gap"]))
n = o["now"]
for m, ph in n["phases"].items():
    rows.append(dict(id=f"now|{m}", kind="now", model=m, date=n["date"], **{f"p_{p}": ph[p] for p in PH}))
rows.append(dict(id="nowgap", kind="nowgap", date=n["gap_date"], macro=n["macro"], market=n["market"], gap=n["gap"]))
meta = [{"label": "Pre-registration", "value": "taa_inputs/config_taa_core.json, commit 136edbb (17 Dec 2026, before any result)"},
        {"label": "taa_core_test.py", "value": (ROOT / "scripts/taa_core/taa_core_test.py").read_text(), "type": "code", "lang": "python"},
        {"label": "phase_probs_export.py", "value": (ROOT / "scripts/taa_core/phase_probs_export.py").read_text(), "type": "code", "lang": "python"},
        {"label": "export_dashboard.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"}]
json.dump({"rows": rows, "meta": meta}, open(sys.argv[1], "w"))
print(len(rows))
