"""Export the macro-cross scoring matrix for the heat-map dashboard: one row per family x variable x cross x horizon."""
import json, math
from pathlib import Path
import pandas as pd

SRC = Path(__file__).resolve().parents[2] / Path("data/regime_model/macro_crosses/matrix.csv")
STUDY = Path(__file__).resolve().parents[2] / Path("scripts/macro_cross_study.py")
T = pd.read_csv(SRC)
cols = ["family", "var", "cross", "h", "prior", "sign_ok", "pr_beta", "pr_t", "pr_q", "pr_adjr2", "econ_pa",
        "ex_beta", "ex_t", "ex_q", "ex_adjr2", "oos_r2", "cw_p", "net_sharpe", "stab_share", "joint_t", "reality_check_p"]
rows = []
for r in T[cols].to_dict(orient="records"):
    rows.append({k: (None if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v)) for k, v in r.items()})
meta = [{"label": "export_heatmap.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "macro_cross_study.py", "value": STUDY.read_text(), "type": "code", "lang": "python"},
        {"label": "Input", "value": "matrix.csv (scored once, 8 Dec 2026; spec taa_inputs/config_crosses.json, commit 8423554)"}]
Path("data/regime_model/macro_crosses/heatmap_matrix.json").write_text(json.dumps({"rows": rows, "meta": meta}, default=lambda o: bool(o) if isinstance(o, (bool,)) else str(o)))
print(len(rows))
