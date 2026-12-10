"""Six-market version of the deck's portfolio slide (Chloe, 10 Dec 2026): the same statistics as us_combo_check.py, computed
from taa_combo_check.py's saved monthly series (six-market 60/40, trend overlay, FX sleeve x0.5; net of costs, excess over cash).
    python scripts/deck/intl_combo_stats.py  ->  data/regime_model/intl_combo_check.json"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "data/regime_model/taa_combo_check_months.csv", index_col=0, parse_dates=True)
P = {"US 60/40 alone": d.saa, "+ currencies, no overlay": d.saa + 0.5 * d.fx, "+ trend overlay, no currencies": d.overlay,
     "+ trend overlay + currencies": d.combo}   # keys match us_combo_check.json so the deck reads both the same way


def stats(x):
    w = np.cumprod(1 + x); y = np.expm1(np.log1p(x).rolling(12).sum()).dropna()
    return {"sharpe": float(x.mean() / x.std() * np.sqrt(12)), "ret": float(x.mean() * 12), "vol": float(x.std() * np.sqrt(12)),
            "mdd": float((w / np.maximum.accumulate(w) - 1).min()), "es1": float(x[x <= x.quantile(.05)].mean()),
            "es12": float(y[y <= y.quantile(.05)].mean())}


r5 = (d.combo - d.saa).rolling(60).mean() * 12
json.dump({"window": [str(d.index.min().date()), str(d.index.max().date()), int(len(d))], "fx_mult": 0.5,
           "rows": {k: stats(x) for k, x in P.items()}, "worst_5y_gap_trend_fx": float(r5.min()), "worst_5y_gap_end": str(r5.idxmin().date())},
          open(ROOT / "data/regime_model/intl_combo_check.json", "w"), indent=1)
print(json.dumps({k: round(v["sharpe"], 3) for k, v in {k: stats(x) for k, x in P.items()}.items()}), round(float(r5.min()) * 100, 2), r5.idxmin().date())
