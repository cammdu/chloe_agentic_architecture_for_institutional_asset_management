"""Macro indicator vs asset-cross study (Chloe, 8 Dec 2026). Spec frozen in taa_inputs/config_crosses.json (commit 8423554).

For four macro variables (core inflation level, its direction, own real-time P(late-cycle or recession), change in VIX)
and every A-minus-B cross of 16 assets (120) and of 12 US industries (66), at horizons 1, 3, 6, 12 months:
    explanatory  h-month cross return on the variable measured over the same window
    predictive   return over t+1..t+h on the variable known at t
    walk-forward expanding OLS from 1992, OOS from 2002: OOS R2 vs the historical mean, Clark-West, net-of-cost Sharpe
    nested       each January, pick the best cross from inner OOS evidence up to then, trade it for the year
    multiple tests  Benjamini-Hochberg in sample; stationary-bootstrap reality check out of sample

Run:  python scripts/macro_cross_study.py          (writes data/regime_model/macro_crosses/*, once)
"""
from __future__ import annotations

import json
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from taa_inputs import fx  # noqa: E402
from taa_inputs.multi_data import bond_return  # noqa: E402

M = ROOT / "data/regime_model/market"
OUT = ROOT / "data/regime_model/macro_crosses"
CFG = json.loads((ROOT / "taa_inputs/config_crosses.json").read_text())
W = CFG["window"]
T0, T1 = pd.Timestamp(W["first"]), pd.Timestamp(W["last"])
OOS0, INNER0 = pd.Timestamp(W["oos_first"]), pd.Timestamp(W["inner_oos_first"])
HS = CFG["horizons"]
VARS = list(CFG["variables"])
MIN_PAIRS = 60
LAST_COMPLETE = pd.Timestamp("2026-10-31")   # last complete month in every source (Dec 2026 is partial)
RNG = np.random.default_rng(20261208)


# ----------------------------------------------------------------------------- data
def fred_csv(sid):
    s = pd.read_csv(M / f"{sid}.csv", na_values=".")
    s.columns = ["date", "value"]
    s["date"] = pd.to_datetime(s["date"])
    return pd.to_numeric(s.set_index("date")["value"], errors="coerce").dropna()


def month_end(s):
    return s.resample("ME").last().dropna()


def pct_monthly(s):
    """% change of a monthly series dated on the 1st -> indexed at month-end."""
    s = s.copy(); s.index = s.index + pd.offsets.MonthEnd(0)
    return s.pct_change().dropna()


def french_daily(fn, zipped=True, col=None):
    if zipped:
        z = zipfile.ZipFile(M / fn); text = z.read(z.namelist()[0]).decode("latin-1")
    else:
        text = (M / fn).read_text(encoding="latin-1")
    return text


def french_daily_mkt(fn):
    rows = []
    for line in french_daily(fn).splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5 and len(p[0]) == 8 and p[0].isdigit():
            rows.append((pd.Timestamp(p[0]), float(p[1]) / 100 + float(p[4]) / 100))
    d = pd.DataFrame(rows, columns=["date", "r"]).set_index("date")["r"]
    d = d.mask(d <= -0.99).dropna()
    return (1 + d).resample("ME").prod() - 1


def french_monthly_block(text, header_start, col):
    """First monthly block after a header line containing header_start; returns column col."""
    lines = text.splitlines(); out = {}; on = False; cols = None
    for line in lines:
        p = [x.strip() for x in line.split(",")]
        if not on and header_start in line:
            cols = p; on = True; continue
        if on:
            if len(p[0]) == 6 and p[0].isdigit():
                out[pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0)] = float(p[cols.index(col)]) / 100
            elif out:
                break
    s = pd.Series(out)
    return s.mask(s <= -0.99).dropna()


def industries():
    text = (M / "12_Industry_Portfolios_Daily.csv").read_text(encoding="latin-1")
    lines = text.splitlines(); rows = []; cols = None; on = False
    for line in lines:
        p = [x.strip() for x in line.split(",")]
        if not on and "Average Value Weighted Returns -- Daily" in line:
            on = True; continue
        if on and cols is None and p[0] == "" and len(p) > 5:
            cols = p[1:]; continue
        if on and cols:
            if len(p[0]) == 8 and p[0].isdigit():
                rows.append([pd.Timestamp(p[0])] + [float(v) / 100 for v in p[1:]])
            elif rows:
                break
    d = pd.DataFrame(rows, columns=["date"] + cols).set_index("date")
    d = d.mask(d <= -0.99)
    return ((1 + d).resample("ME").prod(min_count=1) - 1).loc[:LAST_COMPLETE]


def assets():
    A = {}
    dtb3 = month_end(fred_csv("DTB3")) / 100
    A["cash"] = (dtb3 / 12).shift(1)                                   # yield at t earned over t+1
    for k, sid, yrs in [("ust2", "DGS2", 2), ("ust5", "DGS5", 5), ("ust10", "DGS10", 10), ("aaa", "DAAA", 20), ("baa", "DBAA", 20)]:
        A[k] = bond_return(month_end(fred_csv(sid)) / 100, yrs)
    A["us_eq"] = french_daily_mkt("F-F_Research_Data_Factors_daily_CSV.zip")
    me = (M / "Portfolios_Formed_on_ME.CSV").read_text(encoding="latin-1")
    A["us_small"] = french_monthly_block(me, "Lo 30", "Lo 30")
    A["europe"] = french_daily_mkt("Europe_3_Factors_Daily_CSV.zip")
    A["japan"] = french_daily_mkt("Japan_3_Factors_Daily_CSV.zip")
    em = zipfile.ZipFile(M / "Emerging_5_Factors_CSV.zip"); em = em.read(em.namelist()[0]).decode("latin-1")
    A["em"] = french_monthly_block(em, "Mkt-RF", "Mkt-RF") + french_monthly_block(em, "Mkt-RF", "RF")
    A["commod"] = pct_monthly(fred_csv("PALLFNFINDEXM"))
    A["oil"] = month_end(fred_csv("DCOILWTICO")).pct_change().dropna()
    A["metals"] = pct_monthly(fred_csv("PMETAINDEXM"))
    A["gold"] = pct_monthly(fred_csv("IQ12260"))
    S, R, r_us = fx.load(fx.load_config())
    x = fx.excess_returns(S, R, r_us)
    A["g10fx"] = (A["cash"].reindex(x.index) + x.mean(axis=1, skipna=True)).dropna()
    df = pd.DataFrame(A)
    df.index = df.index + pd.offsets.MonthEnd(0)
    return df.groupby(level=0).last().loc[: LAST_COMPLETE]


def variables():
    store = PointInTimeStore(cache_dir=ROOT / "data/regime_model/pit", api_key="unused", max_age_days=1e7)
    dates = pd.date_range(pd.Timestamp("1989-01-31"), T1 + pd.offsets.MonthEnd(13), freq="ME")
    lvl, dirn, pseudo = {}, {}, {}
    h = store.history("CPILFESL")
    for d in dates:
        s = h.as_of(d).dropna()
        if len(s) < 19:
            continue
        yoy = 100 * (s / s.shift(12) - 1)
        lvl[d] = yoy.iloc[-1]; dirn[d] = yoy.iloc[-1] - yoy.iloc[-7]; pseudo[d] = not h.is_vintage_at(d)
    V = pd.DataFrame({"infl_level": pd.Series(lvl), "infl_dir": pd.Series(dirn)})
    res = ROOT / "data/regime_model"
    p = []
    for f in ["eval_cycle_dev_realtime.csv", "holdout_cycle_direct.csv"]:
        e = pd.read_csv(res / f, parse_dates=["date"]).set_index("date")
        p.append(e["p_Late-cycle_h3"] + e["p_Recession_h3"])
    V["p_rec"] = pd.concat(p).groupby(level=0).last()
    vix = month_end(fred_csv("VIXCLS"))
    V["dvix"] = np.log(vix).diff()
    V["_lnvix"] = np.log(vix)
    V.attrs["pseudo_months"] = int(sum(pseudo.values()))
    return V.sort_index()


# ----------------------------------------------------------------------------- helpers
def groups_of(name, cfg):
    a = cfg["assets"].get(name)
    if a:
        g = {a["group"]}
        if name in ("ust5", "ust10"):
            g.add("govt_long")
        return g
    return {k for k, v in cfg["industries"]["groups"].items() if name in v}


def prior(var, A, B):
    """(+1 / -1 / 0): expected sign of beta for cross A-B, 0 = not plausible."""
    pr = CFG["mechanism_priors"][var]
    up, dn = set(pr["up"]), set(pr["down"])
    ga, gb = groups_of(A, CFG), groups_of(B, CFG)
    if ga & up and gb & dn and not (ga & dn) and not (gb & up):
        return 1
    if ga & dn and gb & up and not (ga & up) and not (gb & dn):
        return -1
    return 0


def fwd(ra, rb, h, shift):
    """h-month cross return over months t+1+shift .. t+h+shift, stored at t."""
    la, lb = np.log1p(ra), np.log1p(rb)
    ca = la.rolling(h, min_periods=h).sum().shift(-(h + shift))
    cb = lb.rolling(h, min_periods=h).sum().shift(-(h + shift))
    return np.expm1(ca) - np.expm1(cb)


def nw_se(u, X, lags):
    """Newey-West covariance of OLS coefficients; u residuals, X with constant."""
    n = len(u); XtXi = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    return np.sqrt(np.diag(XtXi @ S @ XtXi))


def ols(y, X, lags):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    se = nw_se(u, X, lags)
    n, k = X.shape
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    return b, b / se, adj


def pnorm2(t):
    from math import erf, sqrt
    return 2 * (1 - 0.5 * (1 + erf(abs(t) / sqrt(2))))


def pnorm1(t):
    from math import erf, sqrt
    return 1 - 0.5 * (1 + erf(t / sqrt(2)))


def nw_t_mean(d, lags):
    d = d - d.mean() if False else d
    X = np.ones((len(d), 1))
    b = d.mean(); u = d - b
    se = nw_se(u, X, lags)[0]
    return b / se if se > 0 else np.nan


def bh(p):
    p = np.asarray(p, float); n = np.sum(~np.isnan(p)); q = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    ranked = p[order] * n / np.arange(1, n + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    return q


def walk_forward(x, y, h, shift):
    """Expanding OLS forecasts f_t and benchmark m_t, with 60-pair rolling betas. Arrays aligned to x."""
    n = len(x); f = np.full(n, np.nan); m = np.full(n, np.nan); b_exp = np.full(n, np.nan); b_roll = np.full(n, np.nan)
    ok = ~np.isnan(x) & ~np.isnan(y)
    xs, ys = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    c = np.cumsum(ok); cx = np.cumsum(xs); cy = np.cumsum(ys); cxx = np.cumsum(xs * xs); cxy = np.cumsum(xs * ys)
    def win(lo, hi):
        g = lambda a: a[hi] - (a[lo - 1] if lo > 0 else 0)
        return g(c), g(cx), g(cy), g(cxx), g(cxy)
    for t in range(n):
        e = t - h - shift
        if e < 0 or np.isnan(x[t]):
            continue
        N, Sx, Sy, Sxx, Sxy = win(0, e)
        if N < MIN_PAIRS:
            continue
        vx = Sxx - Sx * Sx / N
        if vx <= 0:
            continue
        b = (Sxy - Sx * Sy / N) / vx; a = (Sy - b * Sx) / N
        f[t] = a + b * x[t]; m[t] = Sy / N; b_exp[t] = b
        N2, Sx2, Sy2, Sxx2, Sxy2 = win(max(0, e - 59), e)
        v2 = Sxx2 - Sx2 * Sx2 / N2 if N2 else 0
        if N2 >= 48 and v2 > 0:
            b_roll[t] = (Sxy2 - Sx2 * Sy2 / N2) / v2
    return f, m, b_exp, b_roll


def positions(f, h):
    s = pd.Series(np.sign(f))
    return s.rolling(h, min_periods=1).mean().to_numpy()


# ----------------------------------------------------------------------------- main study
def study(R, V, names, family):
    cost = {k: v["cost_bp"] / 1e4 for k, v in CFG["assets"].items()}
    cost.update({k: CFG["industries"]["cost_bp"] / 1e4 for k in R.columns if k not in cost})
    averaged = {k for k, v in CFG["assets"].items() if v.get("averaged")}
    idx = pd.date_range(T0, T1, freq="ME")
    Vx = V.reindex(idx)
    rows, series = [], {}
    # explanatory regressors per horizon (window t+1..t+h)
    expl = {}
    for h in HS:
        E = pd.DataFrame(index=V.index)
        E["infl_level"] = V["infl_level"].rolling(h).mean().shift(-h)
        E["infl_dir"] = V["infl_level"].shift(-h) - V["infl_level"]
        E["p_rec"] = V["p_rec"].rolling(h).mean().shift(-h)
        E["dvix"] = V["_lnvix"].shift(-h) - V["_lnvix"]
        expl[h] = E.reindex(idx)
    regime = {
        "infl_high": Vx["infl_level"] > 2.5, "infl_low": Vx["infl_level"] <= 2.5,
        "prec_high": Vx["p_rec"] > Vx["p_rec"].median(), "prec_low": Vx["p_rec"] <= Vx["p_rec"].median(),
        "early": pd.Series(idx <= pd.Timestamp("2004-12-31"), index=idx), "late": pd.Series(idx > pd.Timestamp("2004-12-31"), index=idx)}
    for A, B in combinations(names, 2):
        shift = 1 if (A in averaged or B in averaged) else 0
        ra, rb = R[A], R[B]
        r1 = (ra - rb).reindex(idx + pd.offsets.MonthEnd(1 + shift)).to_numpy()   # next-month cross return for trading
        for h in HS:
            y_pred = fwd(ra, rb, h, shift).reindex(idx)
            y_expl = fwd(ra, rb, h, 0).reindex(idx)
            for v in VARS:
                rec = {"family": family, "var": v, "A": A, "B": B, "cross": f"{A}-{B}", "h": h, "shift": shift,
                       "prior": prior(v, A, B)}
                # explanatory
                d = pd.concat([expl[h][v], y_expl], axis=1).dropna()
                if len(d) > MIN_PAIRS:
                    z = (d - d.mean()) / d.std()
                    b, t, a = ols(z.iloc[:, 1].to_numpy(), np.c_[np.ones(len(z)), z.iloc[:, 0].to_numpy()], h + 1)
                    rec.update(ex_beta=b[1], ex_t=t[1], ex_p=pnorm2(t[1]), ex_adjr2=a, ex_n=len(d))
                # predictive, full sample
                d = pd.concat([Vx[v], y_pred], axis=1).dropna()
                if len(d) > MIN_PAIRS:
                    z = (d - d.mean()) / d.std()
                    b, t, a = ols(z.iloc[:, 1].to_numpy(), np.c_[np.ones(len(z)), z.iloc[:, 0].to_numpy()], h + 1)
                    q = d.iloc[:, 0].quantile([1 / 3, 2 / 3]).to_numpy()
                    top = d.iloc[:, 1][d.iloc[:, 0] >= q[1]].mean(); bot = d.iloc[:, 1][d.iloc[:, 0] <= q[0]].mean()
                    rec.update(pr_beta=b[1], pr_t=t[1], pr_p=pnorm2(t[1]), pr_adjr2=a, pr_n=len(d),
                               econ_pa=(top - bot) * 12 / h)
                    # stability over six regimes (beta in full-sample standardised units)
                    sb = []
                    for nm, mask in regime.items():
                        dd = z[mask.reindex(z.index).fillna(False).to_numpy()]
                        if len(dd) >= 36:
                            bb = np.linalg.lstsq(np.c_[np.ones(len(dd)), dd.iloc[:, 0]], dd.iloc[:, 1], rcond=None)[0][1]
                            sb.append(bb); rec[f"beta_{nm}"] = bb
                    sb = np.array(sb)
                    rec["stab_share"] = float(np.mean(np.sign(sb) == np.sign(b[1]))) if len(sb) else np.nan
                    rec["stab_sd"] = float(sb.std()) if len(sb) else np.nan
                    rec["sign_ok"] = bool(rec["prior"] != 0 and np.sign(b[1]) == rec["prior"])
                # walk-forward
                x = Vx[v].to_numpy(); y = y_pred.to_numpy()
                f, m, b_exp, b_roll = walk_forward(x, y, h, shift)
                w = positions(f, h)
                pnl = w * r1 - np.abs(np.diff(np.r_[0.0, np.nan_to_num(w)])) * (cost[A] + cost[B])
                series[(family, v, A, B, h)] = pd.DataFrame({"y": y, "f": f, "m": m, "b_exp": b_exp, "b_roll": b_roll,
                                                             "w": w, "pnl": pnl}, index=idx)
                o = (idx >= OOS0) & ~np.isnan(f) & ~np.isnan(y)
                if o.sum() > 24:
                    e1, e0 = (y[o] - f[o]) ** 2, (y[o] - m[o]) ** 2
                    rec["oos_r2"] = 1 - e1.sum() / e0.sum()
                    cw = e0 - e1 + (m[o] - f[o]) ** 2
                    tcw = nw_t_mean(cw, h + 1); rec["cw_t"] = tcw; rec["cw_p"] = pnorm1(tcw) if not np.isnan(tcw) else np.nan
                    po = pnl[(idx >= OOS0) & ~np.isnan(pnl)]
                    rec["net_sharpe"] = po.mean() / po.std() * np.sqrt(12) if po.std() > 0 else np.nan
                    rec["net_ret_pa"] = po.mean() * 12
                    rec["turnover_pa"] = float(np.nanmean(np.abs(np.diff(np.nan_to_num(w[idx >= OOS0])))) * 12)
                rows.append(rec)
    return pd.DataFrame(rows), series


def reality_check(series, family, v, h, crosses, draws=2000, block=12):
    """Max Clark-West t across crosses vs a stationary-bootstrap null (White 2000, recentred)."""
    D = []
    for A, B in crosses:
        s = series[(family, v, A, B, h)]
        o = (s.index >= OOS0)
        y, f, m = s.y.to_numpy()[o], s.f.to_numpy()[o], s.m.to_numpy()[o]
        D.append((y - m) ** 2 - (y - f) ** 2 + (m - f) ** 2)
    D = np.array(D)                                          # crosses x months
    good = ~np.isnan(D).any(axis=0); D = D[:, good]
    if D.shape[1] < 36:
        return np.nan
    n = D.shape[1]; mu = D.mean(1); sd = D.std(1, ddof=1) / np.sqrt(n) * np.sqrt(1 + 2 * h)
    stat = np.max(mu / sd)
    cnt = 0; p = 1 / block
    for _ in range(draws):
        ix = np.empty(n, int); ix[0] = RNG.integers(n)
        for i in range(1, n):
            ix[i] = RNG.integers(n) if RNG.random() < p else (ix[i - 1] + 1) % n
        mb = D[:, ix].mean(1) - mu
        cnt += np.max(mb / sd) >= stat
    return cnt / draws


def nested(series, family, v, h, crosses, cost):
    """Each January, pick the cross with the best inner OOS record, trade it for the year."""
    idx = series[(family, v, *crosses[0], h)].index
    years = range(OOS0.year, T1.year + 1)
    picks, out = {}, []
    for Y in years:
        t0 = pd.Timestamp(f"{Y - 1}-12-31")
        sc = []
        for A, B in crosses:
            s = series[(family, v, A, B, h)]
            sh = 1 if any(CFG["assets"].get(k, {}).get("averaged") for k in (A, B)) else 0
            lim = t0 - pd.offsets.MonthEnd(h + sh)
            win = s[(s.index >= INNER0) & (s.index <= lim)].dropna(subset=["y", "f", "m"])
            if len(win) < 24:
                continue
            r2 = 1 - ((win.y - win.f) ** 2).sum() / ((win.y - win.m) ** 2).sum()
            pn = s.pnl[(s.index >= INNER0) & (s.index <= t0 - pd.offsets.MonthEnd(1 + sh))].dropna()
            shp = pn.mean() / pn.std() * np.sqrt(12) if len(pn) > 12 and pn.std() > 0 else np.nan
            be = s.b_exp.loc[:t0].dropna()
            br = s.b_roll[(s.index >= INNER0) & (s.index <= t0)].dropna()
            stab = float(np.mean(np.sign(br) == np.sign(be.iloc[-1]))) if len(br) and len(be) else np.nan
            sc.append((A, B, r2, shp, stab))
        if not sc:
            continue
        S = pd.DataFrame(sc, columns=["A", "B", "r2", "sharpe", "stab"])
        S["score"] = S[["r2", "sharpe", "stab"]].rank(pct=True).mean(axis=1)
        best = S.sort_values("score", ascending=False).iloc[0]
        picks[Y] = (best.A, best.B)
        s = series[(family, v, best.A, best.B, h)]
        yr = s[(s.index > t0) & (s.index <= min(pd.Timestamp(f"{Y}-12-31"), T1))]
        out.append(yr.assign(cross=f"{best.A}-{best.B}", cA=cost[best.A], cB=cost[best.B]))
    if not out:
        return None
    O = pd.concat(out)
    # switching costs between crosses: close old position, open new
    w = O.w.to_numpy(); cr = O.cross.to_numpy(); cc = (O.cA + O.cB).to_numpy()
    r1 = O.pnl.to_numpy() + np.abs(np.diff(np.r_[0.0, np.nan_to_num(w)])) * cc   # gross pnl of the chosen cross
    tc = np.zeros(len(O))
    for i in range(len(O)):
        if i == 0:
            tc[i] = abs(np.nan_to_num(w[i])) * cc[i]
        elif cr[i] != cr[i - 1]:
            tc[i] = abs(np.nan_to_num(w[i - 1])) * cc[i - 1] + abs(np.nan_to_num(w[i])) * cc[i]
        else:
            tc[i] = abs(np.nan_to_num(w[i]) - np.nan_to_num(w[i - 1])) * cc[i]
    net = r1 - tc
    ok = ~np.isnan(O.y) & ~np.isnan(O.f)
    e1 = ((O.y - O.f)[ok] ** 2).sum(); e0 = ((O.y - O.m)[ok] ** 2).sum()
    cw = ((O.y - O.m) ** 2 - (O.y - O.f) ** 2 + (O.m - O.f) ** 2)[ok].to_numpy()
    tcw = nw_t_mean(cw, h + 1)
    nn = net[~np.isnan(net)]
    return {"family": family, "var": v, "h": h, "n_candidates": len(crosses),
            "oos_r2": 1 - e1 / e0, "cw_t": tcw, "cw_p": pnorm1(tcw),
            "net_sharpe": nn.mean() / nn.std() * np.sqrt(12) if nn.std() > 0 else np.nan, "net_ret_pa": nn.mean() * 12,
            "picks": {str(k): f"{a}-{b}" for k, (a, b) in picks.items()},
            "n_distinct": len(set(picks.values()))}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    marker = ROOT / "data/regime_model/TAA_CROSSES_SCORED"
    if marker.exists() and "--force-plumbing" not in sys.argv:
        sys.exit("already scored: see data/regime_model/macro_crosses/")
    R = assets(); I = industries(); V = variables()
    R.to_csv(OUT / "asset_returns.csv"); I.loc["1990":].to_csv(OUT / "industry_returns.csv"); V.to_csv(OUT / "variables.csv")
    cost = {k: v["cost_bp"] / 1e4 for k, v in CFG["assets"].items()}
    cost.update({k: CFG["industries"]["cost_bp"] / 1e4 for k in I.columns})
    fams = {"assets": (R, list(CFG["assets"])), "industries": (I, list(I.columns))}
    tabs, allser, nest, rc = [], {}, [], []
    for fam, (D, names) in fams.items():
        print(fam, len(list(combinations(names, 2))), "crosses", flush=True)
        t, s = study(D, V, names, fam); tabs.append(t); allser.update(s)
    T = pd.concat(tabs, ignore_index=True)
    for col in ["ex_p", "pr_p"]:
        T[col.replace("_p", "_q")] = T.groupby(["family", "var", "h"])[col].transform(lambda p: pd.Series(bh(p.to_numpy()), index=p.index))
    # joint predictive regression (direction beyond level, p_rec, dvix), per cross and horizon
    joint = []
    idx = pd.date_range(T0, T1, freq="ME")
    for fam, (D, names) in fams.items():
        averaged = {k for k, v in CFG["assets"].items() if v.get("averaged")}
        for A, B in combinations(names, 2):
            sh = 1 if (A in averaged or B in averaged) else 0
            for h in HS:
                d = pd.concat([V[VARS].reindex(idx), fwd(D[A], D[B], h, sh).reindex(idx).rename("y")], axis=1).dropna()
                if len(d) <= MIN_PAIRS:
                    continue
                z = (d - d.mean()) / d.std()
                b, t, a = ols(z.y.to_numpy(), np.c_[np.ones(len(z)), z[VARS].to_numpy()], h + 1)
                joint.append({"family": fam, "cross": f"{A}-{B}", "h": h, "adjr2": a,
                              **{f"jb_{v}": b[i + 1] for i, v in enumerate(VARS)}, **{f"jt_{v}": t[i + 1] for i, v in enumerate(VARS)}})
    J = pd.DataFrame(joint)
    T = T.merge(J.melt(id_vars=["family", "cross", "h"], value_vars=[f"jt_{v}" for v in VARS], var_name="var", value_name="joint_t")
                .assign(var=lambda x: x["var"].str[3:]), on=["family", "cross", "h", "var"], how="left")
    for fam, (D, names) in fams.items():
        crosses = list(combinations(names, 2))
        for v in VARS:
            plaus = [(a, b) for a, b in crosses if prior(v, a, b) != 0]
            for h in HS:
                p = reality_check(allser, fam, v, h, crosses)
                rc.append({"family": fam, "var": v, "h": h, "reality_check_p": p})
                for lab, cand in [("plausible", plaus), ("all", crosses)]:
                    if cand:
                        r = nested(allser, fam, v, h, cand, cost)
                        if r:
                            nest.append({**r, "candidates": lab})
                print(fam, v, h, "rc p", p, flush=True)
    RC = pd.DataFrame(rc); N = pd.DataFrame(nest)
    T = T.merge(RC, on=["family", "var", "h"], how="left")
    T.to_csv(OUT / "matrix.csv", index=False)
    N.to_json(OUT / "nested.json", orient="records", indent=1)
    # final choice: plausible crosses, mean pct rank over horizons of OOS R2, net Sharpe, stability
    top = {}
    for (fam, v), g in T[T.prior != 0].groupby(["family", "var"]):
        g = g.copy()
        for c in ["oos_r2", "net_sharpe", "stab_share"]:
            g[c + "_rk"] = g.groupby("h")[c].rank(pct=True)
        g["score_h"] = g[["oos_r2_rk", "net_sharpe_rk", "stab_share_rk"]].mean(axis=1)
        agg = g.groupby("cross").agg(score=("score_h", "mean"), oos_r2=("oos_r2", "mean"), net_sharpe=("net_sharpe", "mean"),
                                     stab=("stab_share", "mean"), pr_beta=("pr_beta", "mean"), ex_beta=("ex_beta", "mean"),
                                     sign_ok=("sign_ok", "mean"), min_pr_q=("pr_q", "min"), min_ex_q=("ex_q", "min"),
                                     best_cw_p=("cw_p", "min"))
        top[f"{fam}|{v}"] = agg.sort_values("score", ascending=False).head(3).reset_index().to_dict(orient="records")
    summary = {"spec": "taa_inputs/config_crosses.json", "spec_commit": "8423554", "run": pd.Timestamp.now().isoformat(),
               "pseudo_realtime_inflation_months": V.attrs.get("pseudo_months"),
               "top3": top, "reality_check": rc, "nested": nest}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if "--force-plumbing" not in sys.argv:
        marker.write_text(pd.Timestamp.now().isoformat())
    print("done")


if __name__ == "__main__":
    main()
