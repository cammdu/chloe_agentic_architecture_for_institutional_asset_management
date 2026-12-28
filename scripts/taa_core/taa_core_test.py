"""Core TAA crosses by cycle phase, and the macro-vs-market gap. Pre-registered in
taa_inputs/config_taa_core.json (commit 136edbb, 17 Dec 2026) before any of this was computed.
Run from the repo root after scripts/taa_core/phase_probs_export.py:
    python scripts/taa_core/taa_core_test.py
Writes data/regime_model/taa_core/taa_core.json."""
import json, sys
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats

ROOT = Path.cwd(); sys.path[:0] = [str(ROOT)]
from regime_model.pit_data import PointInTimeStore

CFG = json.load(open(ROOT / "taa_inputs/config_taa_core.json"))
D = ROOT / "data/regime_model"
PH = CFG["phases"]; CROSSES = CFG["crosses"]
HS = [CFG["horizons"]["primary"]] + CFG["horizons"]["robustness"]
MODELS = ["pr15_corrected", "pr15_raw", "rule_out"]
T0 = pd.Timestamp(CFG["window"]["first_decision"]); OOS0 = pd.Timestamp(CFG["window"]["oos_first"])
MIN_SHIFT = 24

# ---------- data
R = pd.read_csv(ROOT / CFG["asset_returns"].split(" ")[0], index_col=0, parse_dates=True)
R.index = R.index + pd.offsets.MonthEnd(0)
PP = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)

def fwd(a, b, h):
    """annualised h-month cross return over months t+1..t+h, stored at t"""
    ga = np.exp(np.log1p(R[a]).rolling(h, min_periods=h).sum().shift(-h))
    gb = np.exp(np.log1p(R[b]).rolling(h, min_periods=h).sum().shift(-h))
    return (ga - gb) * 12 / h

def nw_t(y, X, lag):
    """OLS coefficients and Newey-West t-statistics"""
    XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y; u = y - X @ b
    Z = X * u[:, None]; S = Z.T @ Z
    for l in range(1, lag + 1):
        w = 1 - l / (lag + 1); G = Z[l:].T @ Z[:-l]; S += w * (G + G.T)
    V = XtX @ S @ XtX
    return b, b / np.sqrt(np.diag(V))

def shifts(n):
    return [s for s in range(MIN_SHIFT, n - MIN_SHIFT + 1)]

def rot_p(stat, null, two_sided=True):
    null = np.asarray(null)
    if two_sided:
        return float((1 + np.sum(np.abs(null) >= abs(stat) - 1e-12)) / (1 + len(null)))
    return float((1 + np.sum(null >= stat - 1e-12)) / (1 + len(null)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (m - i) * p[k])); out[k] = run
    return out

# ---------- test 1: phases
def phase_dev(X, y):
    mu = np.linalg.lstsq(X, y, rcond=None)[0]
    return mu - y.mean(), mu

def phase_block(model, h):
    Xdf = PP[[f"{model}|{p}|h0" for p in PH]]
    Y = pd.DataFrame({c: fwd(*c.split("-"), h) for c in CROSSES})
    d = pd.concat([Xdf, Y], axis=1).loc[T0:].dropna()
    X = d[Xdf.columns].to_numpy(); X = X / X.sum(axis=1, keepdims=True); Ys = d[CROSSES].to_numpy()
    n = len(d); S = shifts(n); w = X.mean(axis=0)
    rows, ctests = [], []
    A_num = []; prior = np.array([[CFG["phase_priors"][p][c] for p in PH] for c in CROSSES])  # 10 x 4
    sd = Ys.std(axis=0, ddof=1)
    dev_all = np.zeros((len(CROSSES), 4)); null_dev = np.zeros((len(S), len(CROSSES), 4))
    for j, c in enumerate(CROSSES):
        y = Ys[:, j]; dev, mu = phase_dev(X, y); dev_all[j] = dev
        _, t = nw_t(y - y.mean(), X, 2 * h)
        for i, s in enumerate(S):
            null_dev[i, j] = phase_dev(np.roll(X, s, axis=0), y)[0]
        for k, p in enumerate(PH):
            rows.append(dict(model=model, h=h, cross=c, phase=p, prior=int(prior[j, k]), dev=float(dev[k]), mean_phase=float(mu[k]),
                             mean_all=float(y.mean()), nw_t=float(t[k]), p_rot=rot_p(dev[k], null_dev[:, j, k]),
                             share=float(w[k])))
        Q = float(np.sum(w * dev ** 2)); Qn = np.sum(w * null_dev[:, j] ** 2, axis=1)
        ctests.append(dict(model=model, h=h, cross=c, Q=Q, p_rot=rot_p(Q, Qn, two_sided=False)))
    for r, ph in zip(holm([r["p_rot"] for r in ctests]), ctests): ph["p_holm"] = float(r)
    mask = prior != 0
    A = float(np.mean((prior * dev_all / sd[:, None])[mask]))
    An = np.array([np.mean((prior * nd / sd[:, None])[mask]) for nd in null_dev])
    hits = int(np.sum(np.sign(dev_all[mask]) == prior[mask]))
    align = dict(model=model, h=h, A=A, p_rot=rot_p(A, An, two_sided=False), cells=int(mask.sum()), hits=hits,
                 n=n, first=str(d.index[0].date()), last=str(d.index[-1].date()), shifts=len(S))
    return rows, ctests, align

# ---------- test 2: market probability, gap
def fred(name):
    s = pd.read_csv(D / f"market/{name}.csv", index_col=0, parse_dates=True)["value"]
    s.index = s.index + pd.offsets.MonthEnd(0); return pd.to_numeric(s, errors="coerce")

store = PointInTimeStore(cache_dir=D / "pit", api_key="unused", max_age_days=1e7)
usrec = store.as_of("USREC", pd.Timestamp("2026-12-04")).astype(float); usrec.index = pd.to_datetime(usrec.index) + pd.offsets.MonthEnd(0)
curve = fred("GS10") - fred("TB3MS"); spread = fred("BAA") - fred("GS10")
M = pd.concat({"curve": curve, "spread": spread, "rec": usrec}, axis=1).loc["1960-01-31":]
M["y12"] = sum(M["rec"].shift(-k) for k in range(1, 13)).clip(upper=1)   # recession in t+1..t+12 (NaN at the end)

def probit_fit(X, y, b0):
    def nll(b):
        z = X @ b; return -np.sum(y * stats.norm.logcdf(z) + (1 - y) * stats.norm.logcdf(-z))
    def grad(b):
        z = X @ b; lam1 = np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z)); lam0 = np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(-z))
        return -X.T @ (y * lam1 - (1 - y) * lam0)
    return optimize.minimize(nll, b0, jac=grad, method="BFGS").x

mkt = {}; b = np.zeros(3); coefs = {}
for t in M.loc["1991-01-31":].index:
    tr = M.loc[: t - pd.offsets.MonthEnd(24)].dropna(subset=["curve", "spread", "y12"])
    X = np.c_[np.ones(len(tr)), tr[["curve", "spread"]].to_numpy()]
    b = probit_fit(X, tr["y12"].to_numpy(), b)
    if pd.notna(M.loc[t, "curve"]) and pd.notna(M.loc[t, "spread"]):
        mkt[t] = float(stats.norm.cdf(b @ np.r_[1, M.loc[t, "curve"], M.loc[t, "spread"]]))
    coefs[t] = b.copy()
mkt = pd.Series(mkt, name="market")
macro = (PP["pr15_corrected|Late-cycle|h3"] + PP["pr15_corrected|Recession|h3"]).rename("macro")
lg = lambda p: np.log(p.clip(0.005, 0.995) / (1 - p.clip(0.005, 0.995)))
G = pd.concat([macro, mkt], axis=1).loc[T0:].dropna()
gap = {}
for i in range(59, len(G)):
    g = G.iloc[: i + 1]; x = lg(g["market"]).to_numpy(); y = lg(g["macro"]).to_numpy()
    Xg = np.c_[np.ones(len(g)), x]; bb = np.linalg.lstsq(Xg, y, rcond=None)[0]; e = y - Xg @ bb
    gap[g.index[-1]] = float(e[-1] / e.std(ddof=2))
G["gap"] = pd.Series(gap)

def cw_oos(sig, y, h):
    """walk-forward OLS of y on sig from the first month with 60 usable pairs; forecasts from OOS0"""
    d = pd.concat([sig.rename("x"), y.rename("y")], axis=1).dropna(subset=["x"])
    f, m, yy, idx = [], [], [], []
    for t in d.index:
        if t < OOS0 or pd.isna(d.loc[t, "y"]): continue
        tr = d.loc[: t - pd.offsets.MonthEnd(h)].dropna()
        if len(tr) < 60: continue
        X = np.c_[np.ones(len(tr)), tr["x"]]; bb = np.linalg.lstsq(X, tr["y"].to_numpy(), rcond=None)[0]
        f.append(bb[0] + bb[1] * d.loc[t, "x"]); m.append(tr["y"].mean()); yy.append(d.loc[t, "y"]); idx.append(t)
    f, m, yy = map(np.array, (f, m, yy))
    if len(yy) < 24: return None, None, 0
    r2 = 1 - np.sum((yy - f) ** 2) / np.sum((yy - m) ** 2)
    adj = (yy - m) ** 2 - ((yy - f) ** 2 - (m - f) ** 2)
    _, t = nw_t(adj, np.ones((len(adj), 1)), h)
    return float(r2), float(1 - stats.norm.cdf(t[0])), len(yy)

def zbeta(x, y, h):
    d = pd.concat([x, y], axis=1).dropna(); z = (d - d.mean()) / d.std()
    b, t = nw_t(z.iloc[:, 1].to_numpy(), np.c_[np.ones(len(z)), z.iloc[:, 0].to_numpy()], 2 * h)
    return float(b[1]), float(t[1]), d

def gap_block(h):
    rows = []; gp = np.array([CFG["gap_priors"][c] for c in CROSSES])
    Y = pd.DataFrame({c: fwd(*c.split("-"), h) for c in CROSSES})
    d = pd.concat([G[["gap", "macro", "market"]], Y], axis=1).dropna(subset=["gap"]).dropna()
    n = len(d); S = shifts(n); zs = (d - d.mean()) / d.std()
    gx = zs["gap"].to_numpy(); null = np.zeros((len(S), len(CROSSES))); beta = np.zeros(len(CROSSES))
    for j, c in enumerate(CROSSES):
        y = zs[c].to_numpy(); beta[j] = float(np.polyfit(gx, y, 1)[0])
        for i, s in enumerate(S): null[i, j] = np.polyfit(np.roll(gx, s), y, 1)[0]
    for j, c in enumerate(CROSSES):
        bg, tg, _ = zbeta(d["gap"], d[c], h); bm, tm, _ = zbeta(d["macro"], d[c], h); bk, tk, _ = zbeta(d["market"], d[c], h)
        r2, cwp, noos = cw_oos(G["gap"], Y[c], h)
        rows.append(dict(h=h, cross=c, prior=int(gp[j]), beta=bg, nw_t=tg, p_rot=rot_p(beta[j], null[:, j]),
                         oos_r2=r2, cw_p=cwp, n_oos=noos, beta_macro=bm, t_macro=tm, beta_market=bk, t_market=tk))
    for r, p in zip(rows, holm([r["p_rot"] for r in rows])): r["p_holm"] = float(p)
    mask = gp != 0
    A = float(np.mean(gp[mask] * beta[mask])); An = (null[:, mask] * gp[mask]).mean(axis=1)
    r2s = [r["oos_r2"] for r in rows if r["prior"] != 0 and r["oos_r2"] is not None]
    align = dict(h=h, A=A, p_rot=rot_p(A, An, two_sided=False), crosses=int(mask.sum()),
                 hits=int(np.sum(np.sign(beta[mask]) == gp[mask])), mean_oos_r2=float(np.mean(r2s)) if r2s else None,
                 n=n, first=str(d.index[0].date()), last=str(d.index[-1].date()), shifts=len(S))
    return rows, align

out = {"config": "taa_inputs/config_taa_core.json (commit 136edbb)", "phase": [], "phase_cross": [], "phase_alignment": [],
       "gap": [], "gap_alignment": []}
for m, h in product(MODELS, HS):
    r, c, a = phase_block(m, h); out["phase"] += r; out["phase_cross"] += c; out["phase_alignment"].append(a)
for h in HS:
    r, a = gap_block(h); out["gap"] += r; out["gap_alignment"].append(a)
G2 = pd.concat([G[["macro", "market", "gap"]]], axis=1)
out["series"] = [dict(date=str(t.date()), macro=round(float(r.macro), 4), market=round(float(r.market), 4),
                      gap=None if pd.isna(r.gap) else round(float(r.gap), 3)) for t, r in G2.iterrows()]
last = PP.index.max()
out["now"] = dict(date=str(last.date()), phases={m: {p: round(float(PP.loc[last, f"{m}|{p}|h0"]), 4) for p in PH} for m in MODELS},
                  macro=round(float(G2["macro"].iloc[-1]), 4), market=round(float(G2["market"].iloc[-1]), 4),
                  gap=round(float(G2["gap"].iloc[-1]), 3), gap_date=str(G2.index[-1].date()))
lc = coefs[max(coefs)]; out["market_probit_latest"] = dict(const=float(lc[0]), curve=float(lc[1]), spread=float(lc[2]))
json.dump(out, open(D / "taa_core/taa_core.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("phase_alignment", "gap_alignment", "now", "market_probit_latest")}, indent=1))
