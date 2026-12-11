"""Heat map 'Where each signal stands now' panel: late cycle or recession probability from the corrected cycle model.

Chloe, 11 Dec 2026: apply the corrected model to this panel only. Previously the panel showed the direct model's raw
3-month-ahead P(Late-cycle) + P(Recession) (macro_cross_study.variables()['p_rec']). Here the reading is the corrected
model: ensemble (0.5 direct + 0.5 real-time persistence, as regime_calibrate_cycle.ensemble_inputs) at h = 3, passed
through the frozen correction (calibration.apply with theta from regime_feedback.py, fitted once on 1992-2014),
then P(Late-cycle) + P(Recession). Monthly, real-time walk-forward forecasts, January 1992 to November 2026.
Only the p_rec row of indicators_now.json changes; the other rows are copied unchanged. Keyless: cached data only.
Usage: python scripts/deck/heatmap_prec_corrected.py <current indicators_now.json> <output json>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from regime_calibrate_cycle import ensemble_inputs  # noqa: E402
import regime_compare_cycle as rc  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model import calibration as cal  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
LAST = pd.Timestamp("2026-11-30")
fb = json.loads((ROOT / "data/regime_model/regime_feedback.json").read_text())
th = np.array(fb["correction and nowcast"]["theta (a, b_Recovery, b_Expansion, b_Late-cycle)"])
store = PointInTimeStore()
parts = []
for f in ("eval_cycle_dev_realtime.csv", "holdout_cycle_direct.csv"):
    idx, P, _ = ensemble_inputs(rc.D / f, store)
    Q = cal.apply(P[3], th)
    parts.append(pd.Series(Q[:, 2] + Q[:, 3], index=idx))
s = pd.concat(parts)
x = (s[~s.index.duplicated(keep="last")].sort_index().loc["1992-01-31":LAST] * 100).dropna()
cur = float(x.iloc[-1]); cuts = np.quantile(x.values, [.2, .4, .6, .8]); back = lambda n: float(x.iloc[-1 - n])
D = json.loads(Path(src).read_text())
for r in D["rows"]:
    if r["var"] != "p_rec":
        continue
    r.update(asof="Corrected model reading for Nov 2026", date=str(x.index[-1].date()), value=round(cur, 3),
             pct=round(float((x.values <= cur).mean()), 4), quintile=f'Q{int(np.searchsorted(cuts, cur, side="right")) + 1}',
             v1=round(back(1), 3), v3=round(back(3), 3), v6=round(back(6), 3), v12=round(back(12), 3),
             chg1=round(cur - back(1), 3), chg3=round(cur - back(3), 3), chg6=round(cur - back(6), 3), chg12=round(cur - back(12), 3),
             cuts=json.dumps([round(float(c), 3) for c in cuts]), hist=json.dumps([round(float(z), 3) for z in x.values]),
             recent=json.dumps([[str(d.date()), round(float(z), 3)] for d, z in x.iloc[-13:].items()]), n=len(x))
    print({k: v for k, v in r.items() if k not in ("hist", "recent")})
D["meta"] = [m for m in D["meta"] if m.get("label") != Path(__file__).name]
D["meta"].append({"label": Path(__file__).name, "value": Path(__file__).read_text(), "type": "code", "lang": "python"})
Path(dst).write_text(json.dumps(D, indent=1))
