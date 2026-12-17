"""Forward log of the late-cycle defensive signal (taa_inputs/config_late_cycle_forward.json).
Run from the repo root after the month's phase probabilities and returns are updated:
    python scripts/taa_core/forward_log.py record   # add positions for decision months not yet logged
    python scripts/taa_core/forward_log.py score    # fill realised returns where they exist; print the running score"""
import json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.cwd(); D = ROOT / "data/regime_model"
LOG = ROOT / "taa_inputs/forward/late_cycle_forward_log.csv"
FIRST = pd.Timestamp("2026-11-30")
MODELS = ["pr15_raw", "pr15_corrected", "rule_out"]
CROSSES = ["cash-baa", "ust2-baa", "ust10-baa"]
COST = {k: v["cost_bp"] for k, v in json.load(open(ROOT / "taa_inputs/config_crosses.json"))["assets"].items()}
CB = float(np.mean([(COST[c.split("-")[0]] + COST[c.split("-")[1]]) / 1e4 for c in CROSSES]))
_live = D / "taa_core/live/basket_returns.csv"   # refreshed monthly by forward_monthly.py; same construction as the 8 Dec file
R = pd.read_csv(_live if _live.exists() else D / "macro_crosses_8dec/asset_returns.csv", index_col=0, parse_dates=True); R.index = R.index + pd.offsets.MonthEnd(0)
PP = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)
COLS = ["decision_month", "model", "late_prob", "z", "position", "forecast_3m", "hist_mean_3m", "recorded_at",
        "ret_next_month", "pnl_net", "ret_3m", "filled_at"]

def basket_m1():
    return pd.concat({c: R[c.split("-")[0]] - R[c.split("-")[1]] for c in CROSSES}, axis=1).mean(axis=1, skipna=False)

def basket_fwd(h):
    out = []
    for c in CROSSES:
        a, b = c.split("-")
        ga = np.exp(np.log1p(R[a]).rolling(h, min_periods=h).sum().shift(-h)); gb = np.exp(np.log1p(R[b]).rolling(h, min_periods=h).sum().shift(-h))
        out.append((ga - gb) * 12 / h)
    return pd.concat(out, axis=1).mean(axis=1, skipna=False)

def load():
    return pd.read_csv(LOG, parse_dates=["decision_month"]) if LOG.exists() else pd.DataFrame(columns=COLS)

def record():
    log = load(); now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); y3 = basket_fwd(3); new = []
    for m in MODELS:
        s = PP[f"{m}|Late-cycle|h0"].loc["1992-01-31":].dropna()
        for t in s.index[s.index >= FIRST]:
            if ((log["model"] == m) & (pd.to_datetime(log["decision_month"]) == t)).any(): continue
            hist = s.loc[:t]; z = float((hist.iloc[-1] - hist.mean()) / hist.std())
            tr = pd.concat([s.rename("x"), y3.rename("y")], axis=1).loc[: t - pd.offsets.MonthEnd(3)].dropna()
            X = np.c_[np.ones(len(tr)), tr["x"]]; b = np.linalg.lstsq(X, tr["y"].to_numpy(), rcond=None)[0]
            new.append(dict(decision_month=t.date().isoformat(), model=m, late_prob=round(float(hist.iloc[-1]), 4), z=round(z, 3),
                            position=round(float(np.clip(z, -1, 1)), 3), forecast_3m=round(float(b[0] + b[1] * hist.iloc[-1]), 4),
                            hist_mean_3m=round(float(tr["y"].mean()), 4), recorded_at=now))
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    log["decision_month"] = pd.to_datetime(log["decision_month"]).dt.date.astype(str)
    log.reindex(columns=COLS).sort_values(["decision_month", "model"]).to_csv(LOG, index=False)
    print(pd.DataFrame(new).to_string() if new else "nothing new to record")

def score():
    log = load(); now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"); m1 = basket_m1(); y3 = basket_fwd(3)
    log["decision_month"] = pd.to_datetime(log["decision_month"])
    for i, r in log.iterrows():
        t = r["decision_month"]; nxt = t + pd.offsets.MonthEnd(1)
        if pd.isna(r["ret_next_month"]) and nxt in m1.index and pd.notna(m1.get(nxt)):
            prev = log[(log["model"] == r["model"]) & (log["decision_month"] < t)].sort_values("decision_month")
            p0 = float(prev["position"].iloc[-1]) if len(prev) else 0.0
            log.at[i, "ret_next_month"] = round(float(m1[nxt]), 5)
            log.at[i, "pnl_net"] = round(float(r["position"] * m1[nxt] - CB * abs(r["position"] - p0)), 5)
            log.at[i, "filled_at"] = now
        if pd.isna(r["ret_3m"]) and pd.notna(y3.get(t)):
            log.at[i, "ret_3m"] = round(float(y3[t]), 5)
    log["decision_month"] = log["decision_month"].dt.date.astype(str)
    log.reindex(columns=COLS).to_csv(LOG, index=False)
    for m, g in log.groupby("model"):
        done = g.dropna(subset=["pnl_net"]); f = g.dropna(subset=["ret_3m"])
        r2 = (1 - ((f.ret_3m - f.forecast_3m) ** 2).sum() / ((f.ret_3m - f.hist_mean_3m) ** 2).sum()) if len(f) else float("nan")
        print(m, "months scored", len(done), "cum net", round(done.pnl_net.sum(), 4), "| 3m forecasts scored", len(f), "OOS R2", round(r2, 4) if len(f) else "n/a")

if __name__ == "__main__":
    {"record": record, "score": score}[sys.argv[1]]()
