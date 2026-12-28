"""Out-of-sample test of the late-cycle defensive signal, pre-registered in taa_inputs/config_late_cycle.json
(commit d4e2af7, 17 Dec 2026). Run from the repo root: python scripts/taa_core/late_cycle_test.py
Writes data/regime_model/taa_core/late_cycle.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path.cwd(); D = ROOT / "data/regime_model"
CFG = json.load(open(ROOT / "taa_inputs/config_late_cycle.json"))
COST = {k: v["cost_bp"] for k, v in json.load(open(ROOT / "taa_inputs/config_crosses.json"))["assets"].items()}
CROSSES = CFG["crosses"]; HS = [CFG["horizons"]["primary"]] + CFG["horizons"]["robustness"]
MODELS = ["pr15_corrected", "pr15_raw", "rule_out"]
T0, OOS0 = pd.Timestamp("1992-01-31"), pd.Timestamp(CFG["walk_forward"]["forecasts_from"])
R = pd.read_csv(D / "macro_crosses_8dec/asset_returns.csv", index_col=0, parse_dates=True); R.index = R.index + pd.offsets.MonthEnd(0)
PP = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)

def fwd(a, b, h):
    ga = np.exp(np.log1p(R[a]).rolling(h, min_periods=h).sum().shift(-h)); gb = np.exp(np.log1p(R[b]).rolling(h, min_periods=h).sum().shift(-h))
    return (ga - gb) * 12 / h

def nw_t(y, X, lag):
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; u = y - X @ b; Z = X * u[:, None]; S = Z.T @ Z
    for l in range(1, lag + 1):
        G = Z[l:].T @ Z[:-l]; S += (1 - l / (lag + 1)) * (G + G.T)
    return b, b / np.sqrt(np.diag(XtX @ S @ XtX))

def walk(sig, y, h):
    d = pd.concat([sig.rename("x"), y.rename("y")], axis=1).loc[T0:].dropna(subset=["x"])
    f, m, yy = [], [], []
    for t in d.index:
        if t < OOS0 or pd.isna(d.loc[t, "y"]): continue
        tr = d.loc[: t - pd.offsets.MonthEnd(h)].dropna()
        if len(tr) < 60: continue
        X = np.c_[np.ones(len(tr)), tr["x"]]; bb = np.linalg.lstsq(X, tr["y"].to_numpy(), rcond=None)[0]
        f.append(bb[0] + bb[1] * d.loc[t, "x"]); m.append(tr["y"].mean()); yy.append(d.loc[t, "y"])
    f, m, yy = map(np.array, (f, m, yy))
    r2 = 1 - np.sum((yy - f) ** 2) / np.sum((yy - m) ** 2)
    adj = (yy - m) ** 2 - ((yy - f) ** 2 - (m - f) ** 2); _, t = nw_t(adj, np.ones((len(adj), 1)), h)
    return float(r2), float(1 - stats.norm.cdf(t[0])), int(len(yy))

def insample(sig, y, h):
    d = pd.concat([sig, y], axis=1).loc[T0:].dropna(); z = ((d - d.mean()) / d.std()).to_numpy()
    b = np.polyfit(z[:, 0], z[:, 1], 1)[0]; n = len(z)
    null = [np.polyfit(np.roll(z[:, 0], s), z[:, 1], 1)[0] for s in range(24, n - 23)]
    _, t = nw_t(z[:, 1], np.c_[np.ones(n), z[:, 0]], 2 * h)
    return float(b), float(t[1]), float((1 + np.sum(np.abs(null) >= abs(b))) / (1 + len(null)))

def trade(sig):
    r1 = pd.concat({c: (R[c.split("-")[0]] - R[c.split("-")[1]]).shift(-1) for c in CROSSES}, axis=1).mean(axis=1)   # next-month basket return at t
    cost = np.mean([(COST[c.split("-")[0]] + COST[c.split("-")[1]]) / 1e4 for c in CROSSES])
    s = sig.loc[T0:].dropna(); mu = s.expanding(60).mean(); sd = s.expanding(60).std()
    pos = ((s - mu) / sd).clip(-1, 1)
    df = pd.concat({"pos": pos, "r": r1}, axis=1).loc[OOS0:].dropna()
    turn = df["pos"].diff().abs().fillna(df["pos"].abs())
    net = df["pos"] * df["r"] - cost * turn; gross = df["pos"] * df["r"]
    _, t = nw_t(net.to_numpy(), np.ones((len(net), 1)), 3)
    return dict(months=int(len(net)), first=str(net.index[0].date()), last=str(net.index[-1].date()), ann_net=float(net.mean() * 12),
                ann_gross=float(gross.mean() * 12), vol=float(net.std() * np.sqrt(12)), sharpe_net=float(net.mean() / net.std() * np.sqrt(12)),
                t_net=float(t[0]), avg_abs_pos=float(df["pos"].abs().mean()), turnover_pa=float(turn.mean() * 12), cost_bp=float(cost * 1e4),
                cum=[dict(date=str(k.date()), v=round(float(v), 5)) for k, v in net.cumsum().items()], pos_now=float(pos.iloc[-1]), pos_date=str(pos.index[-1].date()))

out = {"config": "taa_inputs/config_late_cycle.json (commit d4e2af7)", "rows": [], "trades": {}}
for m in MODELS:
    sig = PP[f"{m}|Late-cycle|h0"].rename("late")
    for h in HS:
        Y = {c: fwd(*c.split("-"), h) for c in CROSSES}; Y["basket"] = pd.concat(Y, axis=1).mean(axis=1, skipna=False)
        for c, y in Y.items():
            r2, cw, n = walk(sig, y, h); b, t, p = insample(sig, y, h)
            out["rows"].append(dict(model=m, h=h, cross=c, oos_r2=r2, cw_p=cw, n_oos=n, beta=b, t=t, p_rot=p))
    out["trades"][m] = trade(sig)
P = {(r["model"], r["h"], r["cross"]): r for r in out["rows"]}
prim = P[("pr15_corrected", 3, "basket")]; tr = out["trades"]["pr15_corrected"]
ready = prim["oos_r2"] > 0 and prim["cw_p"] < 0.05 and tr["sharpe_net"] > 0
robust = ready and all(P[(m, 3, "basket")]["beta"] > 0 for m in ("pr15_raw", "rule_out")) and any(P[(m, 3, "basket")]["cw_p"] < 0.10 for m in ("pr15_raw", "rule_out"))
out["verdict"] = dict(ready=bool(ready), robust=bool(robust))
json.dump(out, open(D / "taa_core/late_cycle.json", "w"), indent=1)
print(pd.DataFrame(out["rows"]).round(3).to_string())
print({m: {k: round(v, 3) for k, v in t.items() if isinstance(v, float)} for m, t in out["trades"].items()})
print(out["verdict"])
