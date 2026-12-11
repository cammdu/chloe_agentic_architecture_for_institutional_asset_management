"""Numbers for the "Addressing feedback" slide on the regime model (Chloe, 11 Dec 2026).

Uses only cached data and the stored walk-forward forecasts; nothing is refitted except where noted.
    1. calibration    reliability of the ensemble at h = 1 on the real-time development window (1992-2014)
                      and the one-time holdout (2015-2024), four-way and two-way ({Late-cycle, Recession}
                      vs {Recovery, Expansion}), with the noise band of a perfectly calibrated forecaster
    2. baselines      equal chance of each phase (p = 1/4, log loss ln 4 = 1.386) next to climatology;
                      Diebold-Mariano of the ensemble against each (Newey-West, >= 3 lags)
    3. drivers        in-sample ablation on the latest fit (refit 2025-12-31): each input group set to its
                      training average, increase in the direct model's log loss at lead 1, 1980-2024, final key
    4. asset returns  annualised mean monthly return in each phase of the final key, 1986-2024 (same month)
    5. correction     the per-phase log-linear map of calibration.py (4 parameters, same priors), fitted ONCE on
                      the real-time development forecasts 1992-2014 against today's final key, then frozen and
                      applied to the 2015-2024 holdout. Caveat: the holdout had been scored once before (4 Dec).
    6. nowcast        the live run (regime_model.run) as of 2 Oct, 2 Nov and 2 Dec 2026 from the cached data,
                      raw and with the frozen correction
Output: data/regime_model/regime_feedback.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import regime_compare_cycle as rc  # noqa: E402
from regime_calibrate_cycle import ensemble_inputs, ece_noise_band  # noqa: E402
from regime_model import answer_keys as ak, scoring as sc, inputs, cycle_direct as cd  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.run import load_or_fit, SEED  # noqa: E402

H, K = (0, 1, 3), 4
LATE = [ak.PHASES.index("Late-cycle"), ak.PHASES.index("Recession")]
LN4 = float(np.log(4))


def reliability(p, hit, edges=(0, .1, .2, .3, .4, .5, .6, .7, 1.0)):
    b = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    return [{"bin": f"{edges[k]:.1f}-{edges[k+1]:.1f}", "n": int((b == k).sum()),
             "forecast": float(p[b == k].mean()), "observed": float(hit[b == k].mean())}
            for k in range(len(edges) - 1) if (b == k).sum() > 0]


def two_way_noise(p2, n_sim=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = [sc.ece_one_vs_rest(p2, (rng.random(len(p2)) < p2).astype(float)) for _ in range(n_sim)]
    return {"median": float(np.median(out)), "p95": float(np.quantile(out, 0.95))}


def window(name, P, bench, idx, key, limit=None):
    tgt = {h: idx + pd.offsets.MonthEnd(h) if h else idx for h in H}
    m = np.ones(len(idx), bool) if limit is None else np.array(tgt[3] <= limit)
    Y = {h: np.array([ak.PHASES.index(key[t]) for t in tgt[h][m]]) for h in H}
    def loss(Q):
        return sum(sc.WEIGHTS[h] * -np.log(np.maximum(Q[h][m][np.arange(m.sum()), Y[h]], 0.002)) for h in H)
    le, lc = loss(P), loss(bench["Climatology (real-time)"])
    lu = np.full(m.sum(), LN4)
    P1, y1 = P[1][m], Y[1]
    p2, y2 = P1[:, LATE].sum(1), np.isin(y1, LATE).astype(float)
    r = {"months": [str(idx[m][0].date()), str(idx[m][-1].date()), int(m.sum())],
         "weighted log loss": {"ensemble": float(le.mean()), "climatology": float(lc.mean()), "equal chance": LN4,
                               "direct": float(loss({h: rc.probs(bench['_direct'], h) for h in H}).mean()) if '_direct' in bench else None,
                               "persistence": float(loss(bench["Persistence (real-time)"]).mean())},
         "skill vs climatology": float(1 - le.mean() / lc.mean()),
         "skill vs equal chance": float(1 - le.mean() / LN4),
         "climatology vs equal chance": float(1 - lc.mean() / LN4),
         "DM ensemble vs climatology": sc.diebold_mariano(le, lc, h=3),
         "DM ensemble vs equal chance": sc.diebold_mariano(le, lu, h=3),
         "hit h1": float(np.mean(P1.argmax(1) == y1)),
         "four-way h1": {ak.PHASES[k]: {"mean forecast": float(P1[:, k].mean()), "observed": float((y1 == k).mean()),
                                        "ECE": sc.ece_one_vs_rest(P1[:, k], (y1 == k).astype(float))} for k in range(K)},
         "four-way pooled reliability h1": reliability(P1.ravel(), np.eye(K)[y1].ravel()),
         "ECE noise band four-way": ece_noise_band(P1),
         "two-way h1": {"mean forecast": float(p2.mean()), "observed": float(y2.mean()),
                        "ECE": sc.ece_one_vs_rest(p2, y2), "noise band": two_way_noise(p2),
                        "hit": float(np.mean((p2 > .5) == (y2 == 1))),
                        "reliability": reliability(p2, y2, (0, .2, .4, .6, .8, 1.0))}}
    print(f"== {name} {r['months']}")
    print(json.dumps({k: v for k, v in r.items() if 'reliability' not in k}, indent=1, default=float)[:2500])
    return r


def drivers(store, today, key):
    params = load_or_fit(store, today, ROOT / "data/regime_model/params", SEED)
    e, _ = inputs.cycle_evidence(store, today, params["factor"])
    X = cd.feature_frame(e, inputs.drivers(store, today))
    X = X[(X.index >= "1980-01-31") & (X.index <= "2024-11-30")]
    cp = params["cycle"]
    D = cp.design(X)
    tgt = X.index + pd.offsets.MonthEnd(1)
    ok = tgt.isin(key.index)
    y = key.reindex(tgt[ok]).map(ak.PHASES.index).to_numpy().astype(int)
    def ll(Dm):
        P = np.array([cp.predict(row, 1) for row in Dm[ok]])
        return float(-np.mean(np.log(np.maximum(P[np.arange(len(y)), y], 0.002))))
    base = ll(D)
    groups = {"Activity (payrolls, production, income, sales)": ["f", "f3", "f12"],
              "Unemployment gap": ["gap_u", "dgap_u", "du12"], "Yield curve": ["curve"],
              "Credit spread": ["spread"], "Financial conditions (NFCI)": ["nfci"]}
    out = {"base log loss (lead 1, in-sample)": base, "groups": {}}
    for g, cols in groups.items():
        Dm = D.copy()
        for c in cols:
            Dm[:, 1 + list(cd.FEATURES).index(c)] = 0.0
        out["groups"][g] = ll(Dm) - base
    both = D.copy()
    for c in ("curve", "spread"):
        both[:, 1 + list(cd.FEATURES).index(c)] = 0.0
    out["curve + spread together"] = ll(both) - base
    only = np.zeros_like(D); only[:, 0] = 1
    for c in ("curve", "spread"):
        only[:, 1 + list(cd.FEATURES).index(c)] = D[:, 1 + list(cd.FEATURES).index(c)]
    out["all but curve + spread removed"] = ll(only) - base
    out["intercept only"] = ll(np.c_[np.ones(len(D)), np.zeros((len(D), D.shape[1] - 1))]) - base
    print("== drivers", json.dumps(out, indent=1))
    return out


def asset_returns(key):
    import macro_cross_study as mcs
    A = mcs.assets()[["cash", "us_eq", "ust10", "baa"]]
    A["credit_xs"] = A["baa"] - A["ust10"]
    j = A.join(key.rename("phase"), how="inner").loc["1980-01-31":"2024-11-30"].dropna()
    out = {"window": [str(j.index[0].date()), str(j.index[-1].date())], "phases": {}}
    for ph in ak.PHASES:
        s = j[j["phase"] == ph]
        out["phases"][ph] = {"months": int(len(s)), "share": float(len(s) / len(j)),
                             **{c: float(s[c].mean() * 12) for c in ("cash", "us_eq", "ust10", "baa", "credit_xs")},
                             "us_eq_xs_cash": float((s["us_eq"] - s["cash"]).mean() * 12),
                             "us_eq_hit": float((s["us_eq"] > s["cash"]).mean())}
    out["all"] = {c: float(j[c].mean() * 12) for c in ("cash", "us_eq", "ust10", "baa", "credit_xs")}
    print("== assets", json.dumps(out, indent=1))
    return out


def correction(store, key, settled):
    from regime_model import calibration as cal
    from regime_model.run import run
    def get(f, limit=None):
        idx, P, _ = ensemble_inputs(rc.D / f, store)
        tgt = {h: idx + pd.offsets.MonthEnd(h) if h else idx for h in H}
        m = np.ones(len(idx), bool) if limit is None else np.array(tgt[3] <= limit)
        return {h: P[h][m] for h in H}, {h: np.array([ak.PHASES.index(key[t]) for t in tgt[h][m]]) for h in H}
    Pd, Yd = get("eval_cycle_dev_realtime.csv")
    Ph, Yh = get("holdout_cycle_direct.csv", settled)
    th = cal.fit(np.vstack([Pd[h] for h in H]), np.concatenate([Yd[h] for h in H]))
    def score(P, Y):
        w = sum(sc.WEIGHTS[h] * -np.log(np.maximum(P[h][np.arange(len(Y[h])), Y[h]], 0.002)) for h in H)
        ece = {ak.PHASES[k]: sc.ece_one_vs_rest(P[1][:, k], (Y[1] == k).astype(float)) for k in range(K)}
        return w, {"weighted": float(w.mean()), "ECE h1": ece, "worst ECE h1": max(ece.values()),
                   "mean forecast h1": dict(zip(ak.PHASES, P[1].mean(0).tolist())),
                   "observed h1": dict(zip(ak.PHASES, (np.bincount(Y[1], minlength=K) / len(Y[1])).tolist()))}
    out = {"theta (a, b_Recovery, b_Expansion, b_Late-cycle)": th.tolist()}
    for wn, P, Y in (("dev 1992-2014 (fit)", Pd, Yd), ("holdout 2015-2024", Ph, Yh)):
        Q = {h: cal.apply(P[h], th) for h in H}
        wr, r = score(P, Y); wq, q = score(Q, Y)
        out[wn] = {"raw": r, "corrected": q,
                   "DM corrected vs raw": sc.diebold_mariano(wq, wr, h=3),
                   "DM corrected vs equal chance": sc.diebold_mariano(wq, np.full(len(wq), LN4), h=3),
                   "ECE noise band corrected": ece_noise_band(Q[1])}
    out["nowcast"] = {}
    for d in ("2026-10-02", "2026-11-02", "2026-12-02"):
        r = run(d, f"/tmp/regime_feedback_run_{d}", store=store)
        p = {h: np.array([r["phases"][f"h{h}"][k] for k in ak.PHASES]) for h in H}
        out["nowcast"][d] = {"raw": {f"h{h}": dict(zip(ak.PHASES, p[h].tolist())) for h in H},
                             "corrected": {f"h{h}": dict(zip(ak.PHASES, cal.apply(p[h][None], th)[0].tolist())) for h in H},
                             "inflation high h0": r["inflation_high"]["h0"]}
    print("== correction", json.dumps(out, indent=1, default=float)[:4000])
    return out


def main():
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    settled = pd.Timestamp("2024-12-04")                 # as in the one-time holdout scoring
    res = {}
    idx, P, b = ensemble_inputs(rc.D / "eval_cycle_dev_realtime.csv", store)
    b["_direct"] = pd.read_csv(rc.D / "eval_cycle_dev_realtime.csv", index_col=0, parse_dates=True)
    res["dev real time 1992-2014"] = window("dev", P, b, idx, key)
    idx, P, b = ensemble_inputs(rc.D / "holdout_cycle_direct.csv", store)
    b["_direct"] = pd.read_csv(rc.D / "holdout_cycle_direct.csv", index_col=0, parse_dates=True)
    res["holdout 2015-2024"] = window("holdout", P, b, idx, key, settled)
    res["drivers"] = drivers(store, pd.Timestamp("2026-12-02"), key)
    res["asset returns by phase"] = asset_returns(key)
    res["correction and nowcast"] = correction(store, key, settled)
    (ROOT / "data/regime_model/regime_feedback.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
