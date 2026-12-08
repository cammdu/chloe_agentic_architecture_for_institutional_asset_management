"""Compare cycle-phase forecasters on the development window (1980-2014). Holdout sealed.

Inputs: walk-forward outputs of scripts/regime_eval_cycle.py
    eval_cycle_dev_direct_v1.csv   direct Bayesian multinomial logit, fixed prior (the locked-in model)
    eval_cycle_dev_markov.csv      Markov-switching model (cycle_model.py)
    eval_cycle_dev_halfcauchy.csv  direct model with a half-Cauchy hyperprior (rejected, for the record)
Benchmarks computed here from the answer key, using only labels known at each decision date
(label lag 24 months):
    climatology   p(k) = share of phase k among known labels
    persistence   p(k | last known label j) = (n_jk + 1) / (n_j + 4), n_jk = known pairs (s, s + 24 + h)
                  with phase j at s and k at s + 24 + h   (the best a "same as last known" rule can do)
    Ensemble 50/50 (Chloe, 2 Dec 2026)   p = 0.5 p_direct + 0.5 p_persistence   (linear opinion pool, per
                  horizon; weights fixed, not fitted)
Metrics (scoring.py): log loss per horizon, weighted score 0.2 L0 + 0.5 L1 + 0.3 L3, skill vs
climatology, top-pick hit rate, multiclass Brier and worst one-vs-rest ECE at h = 1, and a
Diebold-Mariano test of each model's monthly weighted loss against the locked-in model
(Newey-West, at least 3 lags).
--realtime (Chloe, 2 Dec 2026): window 1992-2014, all benchmark inputs from the real-time cycle key
(realtime_key.py) as of each forecast date; forecasts still scored against the final reference key.
    direct        eval_cycle_dev_realtime.csv (training labels from the real-time key at each refit)
    persistence   j = the latest month of the real-time key at d (its last classification, no 24-month
                  delay); g = months from that month to the target month d + h;
                  p(k | j) = (n_jk + 1) / (n_j + 4), n_jk = pairs (s, s + g) in the real-time key at d
                  with s + g <= d - 24 months (settled labels only)
    climatology   phase shares of the real-time key at d, months <= d - 24
The same models with retrospective labels are shown on the same window for comparison.
Regime-transition months: target months within 3 months of a phase change in the key, i.e. key(t) differs
from key(t-3) or from key(t+3) (per horizon, on the target month). All other target months are stable.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model import answer_keys as ak, scoring as sc  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.realtime_key import REALTIME_START, realtime_cycle_key  # noqa: E402

D = Path("data/regime_model")
H = (0, 1, 3)
K = len(ak.PHASES)


def probs(df, h):
    return df[[f"p_{p}_h{h}" for p in ak.PHASES]].to_numpy()


def benchmarks(index, key):
    y = key.map(ak.PHASES.index)
    out = {"Climatology": {}, "Persistence (last known label)": {}}
    for h in H:
        pc, pp = [], []
        for d in index:
            cut = d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)
            known = y[y.index <= cut]
            c = np.bincount(known, minlength=K).astype(float)
            c = np.maximum(c / c.sum(), 0.002); pc.append(c / c.sum())
            g = ak.LABEL_LAG_MONTHS + h
            a, b = known.to_numpy()[:-g], known.to_numpy()[g:]
            N = np.ones((K, K)) + np.array([[np.sum((a == i) & (b == j)) for j in range(K)] for i in range(K)])
            pp.append(N[known.iloc[-1]] / N[known.iloc[-1]].sum())
        out["Climatology"][h] = np.array(pc)
        out["Persistence (last known label)"][h] = np.array(pp)
    return out


def realtime_benchmarks(index, store):
    final_usrec = store.as_of("USREC", pd.Timestamp.today().normalize())
    out = {"Climatology (real-time)": {h: [] for h in H}, "Persistence (real-time)": {h: [] for h in H}}
    for d in index:
        rk = realtime_cycle_key(store, d, final_usrec)["phase"].map(ak.PHASES.index)
        cut = d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)
        settled = rk[rk.index <= cut].to_numpy()
        c = np.maximum(np.bincount(settled, minlength=K) / len(settled), 0.002)
        last = rk.index[-1]
        for h in H:
            out["Climatology (real-time)"][h].append(c / c.sum())
            tgt = d + pd.offsets.MonthEnd(h) if h else d + pd.offsets.MonthEnd(0)
            g = max(1, (tgt.year - last.year) * 12 + (tgt.month - last.month))
            a, b = settled[:-g], settled[g:]
            N = np.ones((K, K)) + np.array([[np.sum((a == i) & (b == j)) for j in range(K)] for i in range(K)])
            out["Persistence (real-time)"][h].append(N[rk.iloc[-1]] / N[rk.iloc[-1]].sum())
    return {n: {h: np.array(v) for h, v in m.items()} for n, m in out.items()}


def main_realtime():
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    rt = pd.read_csv(D / "eval_cycle_dev_realtime.csv", index_col=0, parse_dates=True)
    idx = rt.index
    retro = pd.read_csv(D / "eval_cycle_dev_direct_v1.csv", index_col=0, parse_dates=True).loc[idx]
    P = {"Direct (real-time)": {h: probs(rt, h) for h in H}}
    P.update(realtime_benchmarks(idx, store))
    P["Ensemble 50/50 (real-time)"] = {h: 0.5 * P["Direct (real-time)"][h] + 0.5 * P["Persistence (real-time)"][h] for h in H}
    rb = benchmarks(idx, key)
    P["Direct (retrospective labels)"] = {h: probs(retro, h) for h in H}
    P["Persistence (retrospective, 24m lag)"] = rb["Persistence (last known label)"]
    P["Ensemble 50/50 (retrospective)"] = {h: 0.5 * P["Direct (retrospective labels)"][h]
                                          + 0.5 * P["Persistence (retrospective, 24m lag)"][h] for h in H}
    P["Climatology (retrospective)"] = rb["Climatology"]
    report(P, idx, key, "Ensemble 50/50 (real-time)", "Climatology (real-time)", D / "compare_cycle_realtime.csv",
           periods=(("1992", "2000"), ("2001", "2007"), ("2008", "2014")))


def report(P, idx, key, ref, clim_name, path, periods):
    Y = {h: np.array([ak.PHASES.index(key[d + pd.offsets.MonthEnd(h)] if h else key[d]) for d in idx]) for h in H}
    per_h = {n: {h: -np.log(np.maximum(P[n][h][np.arange(len(idx)), Y[h]], 0.002)) for h in H} for n in P}
    loss = {n: sum(sc.WEIGHTS[h] * per_h[n][h] for h in H) for n in P}
    trans = {}
    for h in H:
        tgt = idx + pd.offsets.MonthEnd(h) if h else idx
        k0 = key.reindex(tgt).to_numpy()
        trans[h] = (k0 != key.reindex(tgt - pd.offsets.MonthEnd(3)).to_numpy()) | (k0 != key.reindex(tgt + pd.offsets.MonthEnd(3)).to_numpy())
    clim = loss[clim_name].mean()
    rows = []
    for n in P:
        r = {"model": n, **{f"LL h{h}": per_h[n][h].mean() for h in H}, "weighted": loss[n].mean(),
             "skill vs clim": 1 - loss[n].mean() / clim, "hit rate h1": float(np.mean(P[n][1].argmax(1) == Y[1])),
             "worst ECE h1": max(sc.ece_one_vs_rest(P[n][1][:, k], (Y[1] == k).astype(float)) for k in range(K)),
             **{f"ECE {p[:4]}": sc.ece_one_vs_rest(P[n][1][:, k], (Y[1] == k).astype(float)) for k, p in enumerate(ak.PHASES)},
             "transition": sum(sc.WEIGHTS[h] * per_h[n][h][trans[h]].mean() for h in H),
             "stable": sum(sc.WEIGHTS[h] * per_h[n][h][~trans[h]].mean() for h in H)}
        dm = sc.diebold_mariano(loss[n], loss[ref], h=3)
        r["DM vs ref"], r["p"] = dm["dm"], dm["p_value"]
        for a, b in periods:
            m = (idx >= a) & (idx <= f"{b}-12-31")
            r[f"{a}-{b[2:]}"] = loss[n][m].mean()
        rows.append(r)
    out = pd.DataFrame(rows).set_index("model")
    out.to_csv(preserve(path))
    pd.set_option("display.width", 300)
    print(out.round(3).to_string())


def main():
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    runs = {"Direct Bayesian (locked in)": "eval_cycle_dev_direct_v1.csv", "Markov switching": "eval_cycle_dev_markov.csv",
            "Direct, half-Cauchy prior": "eval_cycle_dev_halfcauchy.csv"}
    P = {name: {h: probs(pd.read_csv(D / f, index_col=0, parse_dates=True), h) for h in H} for name, f in runs.items()}
    idx = pd.read_csv(D / runs["Direct Bayesian (locked in)"], index_col=0, parse_dates=True).index
    P.update(benchmarks(idx, key))
    P["Ensemble 50/50 direct + persistence"] = {h: 0.5 * P["Direct Bayesian (locked in)"][h]
                                                + 0.5 * P["Persistence (last known label)"][h] for h in H}
    Y = {h: np.array([ak.PHASES.index(key[d + pd.offsets.MonthEnd(h)] if h else key[d]) for d in idx]) for h in H}
    loss = {n: sum(sc.WEIGHTS[h] * -np.log(np.maximum(P[n][h][np.arange(len(idx)), Y[h]], 0.002)) for h in H) for n in P}
    clim = loss["Climatology"].mean()
    trans = {}
    for h in H:
        tgt = idx + pd.offsets.MonthEnd(h) if h else idx
        k0 = key.reindex(tgt).to_numpy()
        kb = key.reindex(tgt - pd.offsets.MonthEnd(3)).to_numpy()
        ka = key.reindex(tgt + pd.offsets.MonthEnd(3)).to_numpy()
        trans[h] = (k0 != kb) | (k0 != ka)
    per_h = {n: {h: -np.log(np.maximum(P[n][h][np.arange(len(idx)), Y[h]], 0.002)) for h in H} for n in P}
    rows = []
    for n in P:
        r = {"model": n}
        for h in H:
            r[f"LL h{h}"] = sc.log_loss(P[n][h][np.arange(len(idx)), Y[h]])
        r["weighted"] = loss[n].mean()
        r["skill vs clim"] = 1 - r["weighted"] / clim
        r["hit rate h1"] = float(np.mean(P[n][1].argmax(1) == Y[1]))
        r["Brier h1"] = sc.brier(P[n][1], Y[1])
        r["worst ECE h1"] = max(sc.ece_one_vs_rest(P[n][1][:, k], (Y[1] == k).astype(float)) for k in range(K))
        r["changes/yr h0"] = sc.changes_per_year(P[n][0])
        r["transition"] = sum(sc.WEIGHTS[h] * per_h[n][h][trans[h]].mean() for h in H)
        r["stable"] = sum(sc.WEIGHTS[h] * per_h[n][h][~trans[h]].mean() for h in H)
        dm = sc.diebold_mariano(loss[n], loss["Direct Bayesian (locked in)"], h=3)
        r["DM vs locked-in"], r["p"] = dm["dm"], dm["p_value"]
        for a, b in (("1980", "1985"), ("1986", "1995"), ("1996", "2005"), ("2006", "2014")):
            m = (idx >= a) & (idx <= f"{b}-12-31")
            r[f"{a}-{b[2:]}"] = loss[n][m].mean()
        rows.append(r)
    out = pd.DataFrame(rows).set_index("model")
    out.to_csv(preserve(D / "compare_cycle_dev.csv"))
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    print("transition share of months (h=1):", round(float(trans[1].mean()), 3))


if __name__ == "__main__":
    main_realtime() if "--realtime" in sys.argv else main()
