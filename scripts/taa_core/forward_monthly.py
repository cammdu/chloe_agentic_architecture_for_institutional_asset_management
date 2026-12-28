"""Monthly run of the late-cycle forward test (taa_inputs/config_late_cycle_forward.json).
Run from the repo root early each month, with FRED_API_KEY set:
    python scripts/taa_core/forward_monthly.py [YYYY-MM-DD]   # default: last completed month-end
1. downloads the four FRED daily yields the basket needs (DTB3, DGS2, DGS10, DBAA; fredgraph CSV, no key)
   and rebuilds monthly cash / 2y / 10y / Baa returns exactly as the 8 Dec study did;
2. reruns the macro-only regime models to that month-end (PR15 holdout run; rule-out as published) and
   re-exports their phase probabilities (needs the FRED key for ALFRED vintages);
3. records positions for any new decision month, then fills in returns that are now known (forward_log.py).
Positions already in the log are never rewritten."""
import subprocess, sys, io
from pathlib import Path
import pandas as pd, requests

ROOT = Path.cwd(); sys.path[:0] = [str(ROOT)]
from taa_inputs.multi_data import bond_return

LIVE = ROOT / "data/regime_model/taa_core/live"; LIVE.mkdir(parents=True, exist_ok=True)
d = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else pd.Timestamp.today().normalize().to_period("M").start_time - pd.Timedelta(days=1)
d = d + pd.offsets.MonthEnd(0)
print("decision month", d.date(), flush=True)

def fred(sid):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=60); r.raise_for_status()
    (LIVE / f"{sid}.csv").write_text(r.text)
    s = pd.read_csv(io.StringIO(r.text), na_values="."); s.columns = ["date", "value"]
    s["date"] = pd.to_datetime(s["date"]); return pd.to_numeric(s.set_index("date")["value"], errors="coerce").dropna()

me = lambda s: s.resample("ME").last().dropna()
A = {"cash": (me(fred("DTB3")) / 100 / 12).shift(1)}
for k, sid, yrs in [("ust2", "DGS2", 2), ("ust10", "DGS10", 10), ("baa", "DBAA", 20)]:
    A[k] = bond_return(me(fred(sid)) / 100, yrs)
R = pd.DataFrame(A); R.index = R.index + pd.offsets.MonthEnd(0)
R = R.groupby(level=0).last().loc[:d]          # complete months only
R.to_csv(LIVE / "basket_returns.csv"); print("returns to", R.dropna().index.max().date(), flush=True)

py = sys.executable
for cmd in ([py, "scripts/regime_holdout_forecasts.py", str(d.date()), "--macro-only"],
            [py, "scripts/regime_rule_out_realtime.py", str(d.date())],
            [py, "scripts/taa_core/phase_probs_export.py"],
            [py, "scripts/taa_core/forward_log.py", "record"],
            [py, "scripts/taa_core/forward_log.py", "score"]):
    print("$", " ".join(cmd[1:]), flush=True); subprocess.run(cmd, check=True)
