"""Fit and judge the per-phase recalibration (calibration.py) on the development window only, real time 1992-2014.

Applies the pre-registered adoption rule and writes data/regime_model/calibration_dev.json. Also reports a
noise band for the ECE guardrail: outcomes are simulated as if the forecasts were exactly calibrated
(y ~ Categorical(p_t)), 2000 times, giving the worst one-vs-rest ECE that sampling noise alone produces.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
from regime_model import answer_keys as ak, calibration as cal, scoring as sc  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.realtime_key import realtime_cycle_key  # noqa: E402

H, K = (0, 1, 3), 4


def ensemble_inputs(direct_csv: Path, store):
    rt = pd.read_csv(direct_csv, index_col=0, parse_dates=True)
    idx = rt.index
    b = rc.realtime_benchmarks(idx, store)
    P = {h: 0.5 * rc.probs(rt, h) + 0.5 * b["Persistence (real-time)"][h] for h in H}
    return idx, P, b


def label_fn(store):
    final_usrec = store.as_of("USREC", pd.Timestamp.today().normalize())
    cache = {}
    def f(d):
        if d not in cache:
            cache[d] = realtime_cycle_key(store, d, final_usrec)["phase"].map(ak.PHASES.index)
        return cache[d]
    return f


def metrics(P, Y, mask=None):
    m = {h: np.ones(len(Y[h]), bool) if mask is None else mask[h] for h in H}
    ll = {h: sc.log_loss(P[h][m[h]][np.arange(m[h].sum()), Y[h][m[h]]]) for h in H}
    ece = [sc.ece_one_vs_rest(P[1][m[1]][:, k], (Y[1][m[1]] == k).astype(float)) for k in range(K)]
    return {"LL": {f"h{h}": ll[h] for h in H}, "weighted": sc.weighted_score(ll), "ECE h1": ece,
            "worst ECE h1": max(ece), "hit h1": float(np.mean(P[1][m[1]].argmax(1) == Y[1][m[1]])),
            "mean forecast h1": P[1][m[1]].mean(0).tolist(), "observed h1": np.bincount(Y[1][m[1]], minlength=K).tolist()}


def ece_noise_band(P1, n_sim=2000, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sim):
        y = (rng.random(len(P1))[:, None] > np.cumsum(P1, 1)).sum(1)
        out.append(max(sc.ece_one_vs_rest(P1[:, k], (y == k).astype(float)) for k in range(K)))
    return {"median": float(np.median(out)), "p95": float(np.quantile(out, 0.95))}


def main():
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    idx, P, _ = ensemble_inputs(rc.D / "eval_cycle_dev_realtime.csv", store)
    Y = {h: np.array([ak.PHASES.index(key[d + pd.offsets.MonthEnd(h)] if h else key[d]) for d in idx]) for h in H}
    Q, log = cal.walk_forward(idx, P, label_fn(store))
    active = {h: np.array([d >= log[[i for i, (dd, n, t) in enumerate(log) if t != cal.IDENTITY.tolist()][0]][0]
                           if any(t != cal.IDENTITY.tolist() for _, _, t in log) else False for d in idx]) for h in H}
    res = {"window": "real time, 1992-2014", "fits": [(str(d.date()), n, t) for d, n, t in log],
           "champion": metrics(P, Y), "calibrated": metrics(Q, Y),
           "champion, months with an active map": metrics(P, Y, active),
           "calibrated, months with an active map": metrics(Q, Y, active)}
    lc = np.concatenate([sum(sc.WEIGHTS[h] * -np.log(np.maximum(Q[h][np.arange(len(idx)), Y[h]], 0.002)) for h in H)])
    lp = sum(sc.WEIGHTS[h] * -np.log(np.maximum(P[h][np.arange(len(idx)), Y[h]], 0.002)) for h in H)
    res["DM calibrated vs champion"] = sc.diebold_mariano(lc, lp, h=3)
    res["ECE noise band h1"] = {"champion": ece_noise_band(P[1]), "calibrated": ece_noise_band(Q[1])}
    c, u = res["calibrated"], res["champion"]
    res["adopt"] = bool(c["worst ECE h1"] < u["worst ECE h1"] and c["weighted"] <= u["weighted"])
    out = rc.D / "calibration_dev.json"
    preserve(out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("adopt", "DM calibrated vs champion", "ECE noise band h1")}, indent=1))
    for n in ("champion", "calibrated", "champion, months with an active map", "calibrated, months with an active map"):
        r = res[n]
        print(f"{n:40s} weighted {r['weighted']:.3f} worst ECE {r['worst ECE h1']*100:.1f}pp ECE {np.round(np.array(r['ECE h1'])*100,1)} hit {r['hit h1']:.1%}")
    print("first/last fits:", res["fits"][:3], res["fits"][-1])


if __name__ == "__main__":
    main()
