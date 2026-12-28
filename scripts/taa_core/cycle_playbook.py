"""Cycle playbook: asset-class returns by cycle phase, and which signals predict them inside each phase.
Pre-registered in taa_inputs/config_cycle_playbook.json (committed before this script was run).
Run from the repo root: python scripts/taa_core/cycle_playbook.py
Inputs: data/regime_model/macro_crosses/asset_returns.csv and variables.csv (8 Dec study),
data/regime_model/taa_core/phase_probs.csv (point-in-time phase probabilities), the PIT cache for the hindsight key.
Output: data/regime_model/taa_core/cycle_playbook.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import macro_cross_study as mcs  # noqa: E402  (fwd, ols, nw_se, bh, pnorm2, CFG)
from regime_model import answer_keys as ak  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402

C = json.loads((ROOT / "taa_inputs/config_cycle_playbook.json").read_text())
D = ROOT / "data/regime_model"
PH = C["phase"]["phases"]
T0, T1 = pd.Timestamp(C["window"]["first_decision"]), pd.Timestamp(C["window"]["last_decision"])
SPLIT = pd.Timestamp(C["window"]["split_for_stability"])
HS = C["horizons"]
ASSETS = C["assets"]
SIGS = C["part_B_signals_within_phase"]["signals"]
AVG = {k for k, v in mcs.CFG["assets"].items() if v.get("averaged")}
GROUP = {k: v["group"] for k, v in mcs.CFG["assets"].items()}
SIG_PRIOR = mcs.CFG["mechanism_priors"]
PH_PRIOR = C["part_A_phase_returns"]["priors"]


def groups(a):
    g = {GROUP[a]}
    if a in ("ust5", "ust10"):
        g.add("govt_long")
    return g


def phase_prior(ph, a):
    if a == "cash":
        return 0
    g = groups(a)
    return 1 if g & set(PH_PRIOR[ph]["up"]) else -1 if g & set(PH_PRIOR[ph]["down"]) else 0


def signal_prior(sig, a):
    """Expected sign of the slope of (asset - cash) on the signal; cash is in every 'up' set."""
    if a == "cash":
        return 0
    g, up, dn = groups(a), set(SIG_PRIOR[sig]["up"]), set(SIG_PRIOR[sig]["down"])
    return -1 if (g & dn and not g & up) else 0


def episodes(mask):
    m = mask.astype(int).values
    return int(((m[1:] == 1) & (m[:-1] == 0)).sum() + (m[0] == 1)) if len(m) else 0


def phases():
    P = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)
    out = {}
    for name in ("pr15_raw", "pr15_corrected", "pr15_corrected_rt", "rule_out"):
        F = P[[f"{name}|{p}|h0" for p in PH]].dropna()
        F.columns = PH
        out[name] = F.idxmax(axis=1)
    store = PointInTimeStore(cache_dir=D / "pit", api_key="unused", max_age_days=1e7)
    key = ak.cycle_key(*[store.as_of(s, pd.Timestamp("2026-12-04")) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    key.index = pd.to_datetime(key.index) + pd.offsets.MonthEnd(0)
    out["hindsight"] = key
    return out


def excess(R, a, h):
    sh = 1 if a in AVG else 0
    if a == "cash":
        return mcs.fwd(R["cash"], R["cash"] * 0, h, 0)
    return mcs.fwd(R[a], R["cash"], h, sh)


def wald_equal(b, V):
    k = len(b); Rm = np.zeros((k - 1, k))
    for i in range(k - 1):
        Rm[i, i], Rm[i, i + 1] = 1, -1
    d = Rm @ b
    W = float(d @ np.linalg.pinv(Rm @ V @ Rm.T) @ d)
    from scipy.stats import chi2
    return W, float(chi2.sf(W, k - 1))


def nw_cov(u, X, lags):
    n = len(u); XtXi = np.linalg.inv(X.T @ X); Xu = X * u[:, None]; S = Xu.T @ Xu
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1); G = Xu[l:].T @ Xu[:-l]; S += w * (G + G.T)
    return XtXi @ S @ XtXi


def part_a(R, ph, h):
    idx = pd.date_range(T0, T1, freq="ME")
    rows = []
    for a in ASSETS:
        y = excess(R, a, h).reindex(idx) * 12 / h
        s = ph.reindex(idx)
        ok = y.notna() & s.notna()
        y, s = y[ok], s[ok]
        allm = float(y.mean())
        for p in PH:
            m = (s == p)
            if m.sum() < 2:
                rows.append(dict(asset=a, phase=p, h=h, months=int(m.sum()), episodes=episodes(m)))
                continue
            yp = y[m].values
            t_mean = mcs.nw_t_mean(yp, h)
            X = np.column_stack([np.ones(len(y)), m.astype(float).values])
            b, t, _ = mcs.ols(y.values, X, h)
            rows.append(dict(asset=a, phase=p, h=h, months=int(m.sum()), episodes=episodes(m), mean=float(yp.mean()),
                             t_mean=float(t_mean), all_mean=allm, vs_all=float(b[1] * (1 - m.mean())), t_vs_all=float(t[1]),
                             prior=phase_prior(p, a), few_episodes=episodes(m) < 3))
    return rows


def part_b(R, V, ph, h):
    idx = pd.date_range(T0, T1, freq="ME")
    rows, walds = [], []
    for sig in SIGS:
        x = V[sig].reindex(idx)
        z = (x - x.mean()) / x.std()
        for a in ASSETS:
            y = excess(R, a, h).reindex(idx) * 12 / h
            s = ph.reindex(idx)
            ok = y.notna() & z.notna() & s.notna()
            yy, zz, ss = y[ok], z[ok], s[ok]
            present = [p for p in PH if (ss == p).sum() >= 12]
            Dm = np.column_stack([(ss == p).astype(float).values for p in present])
            X = np.column_stack([Dm, Dm * zz.values[:, None]])
            bcoef = np.linalg.lstsq(X, yy.values, rcond=None)[0]
            u = yy.values - X @ bcoef
            V_ = nw_cov(u, X, h)
            se = np.sqrt(np.diag(V_))
            k = len(present)
            W, pw = wald_equal(bcoef[k:], V_[k:, k:]) if k > 1 else (np.nan, np.nan)
            walds.append(dict(signal=sig, asset=a, h=h, wald=W, p_equal=pw))
            for i, p in enumerate(present):
                bi, ti = bcoef[k + i], bcoef[k + i] / se[k + i]
                halves = []
                for lo, hi in ((T0, SPLIT), (SPLIT + pd.offsets.MonthEnd(1), T1)):
                    mm = (ss == p) & (ss.index >= lo) & (ss.index <= hi)
                    if mm.sum() >= 24 and zz[mm].std() > 0:
                        halves.append(float(np.polyfit(zz[mm].values, yy[mm].values, 1)[0]))
                    else:
                        halves.append(None)
                stable = None if None in halves else bool(np.sign(halves[0]) == np.sign(halves[1]) == np.sign(bi))
                rows.append(dict(signal=sig, asset=a, phase=p, h=h, months=int((ss == p).sum()), b=float(bi), t=float(ti),
                                 p=mcs.pnorm2(ti), prior=signal_prior(sig, a), half1=halves[0], half2=halves[1], stable=stable))
    df = pd.DataFrame(rows)
    df["q"] = np.nan
    for (sig, hh), g in df.groupby(["signal", "h"]):
        df.loc[g.index, "q"] = mcs.bh(g["p"].values)
    def label(r):
        sign_ok = r["prior"] == 0 or np.sign(r["b"]) == r["prior"]
        if r["q"] < 0.10 and sign_ok and r["stable"] is not False:
            return "indicates" if r["stable"] else "indicates_one_half"
        if r["p"] < 0.05 and r["stable"]:
            return "hint"
        return "none"
    df["label"] = df.apply(label, axis=1)
    df["sign_ok"] = df.apply(lambda r: None if r["prior"] == 0 else bool(np.sign(r["b"]) == r["prior"]), axis=1)
    return df.to_dict("records"), walds


def main():
    R = pd.read_csv(D / "macro_crosses/asset_returns.csv", index_col=0, parse_dates=True)
    V = pd.read_csv(D / "macro_crosses/variables.csv", index_col=0, parse_dates=True) if (D / "macro_crosses/variables.csv").exists() \
        else pd.read_csv(D / "macro_crosses_variants/pr15_raw/variables.csv", index_col=0, parse_dates=True)
    P = phases()
    out = {"config": "taa_inputs/config_cycle_playbook.json", "phase_returns": [], "signals": [], "phase_equal_tests": [],
           "phase_months": {}, "current": {}}
    for name, ph in P.items():
        s = ph.reindex(pd.date_range(T0, T1, freq="ME"))
        out["phase_months"][name] = {p: int((s == p).sum()) for p in PH}
        out["phase_months"][name + "_episodes"] = {p: episodes(s == p) for p in PH}
        for h in HS:
            for r in part_a(R, ph, h):
                out["phase_returns"].append(dict(r, model=name))
            rows, walds = part_b(R, V, ph, h)
            out["signals"] += [dict(r, model=name) for r in rows]
            out["phase_equal_tests"] += [dict(w, model=name) for w in walds]
    pp = pd.read_csv(D / "taa_core/phase_probs.csv", index_col=0, parse_dates=True)
    last = pp.index[-1]
    for name in ("pr15_raw", "pr15_corrected", "pr15_corrected_rt", "rule_out"):
        out["current"][name] = {"date": str(last.date()), **{p: float(pp.loc[last, f"{name}|{p}|h0"]) for p in PH}}
    zlast = {}
    for sig in SIGS:
        x = V[sig].loc[T0:T1]; v = V[sig].dropna()
        zlast[sig] = {"date": str(v.index[-1].date()), "value": float(v.iloc[-1]), "z": float((v.iloc[-1] - x.mean()) / x.std())}
    out["current"]["signals"] = zlast
    (D / "taa_core").mkdir(parents=True, exist_ok=True)
    (D / "taa_core/cycle_playbook.json").write_text(json.dumps(out, default=lambda o: None if o is None else (bool(o) if isinstance(o, np.bool_) else float(o))))
    print("written", len(out["phase_returns"]), len(out["signals"]))


if __name__ == "__main__":
    main()
