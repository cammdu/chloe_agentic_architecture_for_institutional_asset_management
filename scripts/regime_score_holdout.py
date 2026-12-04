"""Score the 2015-2026 holdout ONCE for the frozen cycle champion (Chloe, 4 Dec 2026).

Frozen before this script ran: the champion (50/50 direct + persistence, cycle_provisional.json, real-time
training labels) and the calibration step (calibration.py, pre-registered; rejected on the development window
by its own rule, scored here only for the record).
Forecasts: data/regime_model/holdout_cycle_direct.csv (regime_holdout_forecasts.py, probabilities only).
Benchmarks: real-time persistence and climatology, exactly as in `regime_compare_cycle.py --realtime`.
Answer key: the final reference key built today. Labels count as known only once 24 months old, so only
target months <= today - 24 months are scored (2015-01 .. 2024-11 decision months; the common sample for the
weighted score needs h = 3, so decisions run to 2024-08). The OECD growth-cycle dates stop in Sep 2022; after
that the key's Late-cycle months come from our replica (84.4% agreement with the OECD on 1980-2022), so the
score is also shown on targets <= Sep 2022 (published OECD dates only) as a sensitivity check.
Writes data/regime_model/holdout_cycle_scores.json and refuses to run a second time (marker file).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
from regime_calibrate_cycle import ece_noise_band, ensemble_inputs, label_fn  # noqa: E402
from regime_model import answer_keys as ak, calibration as cal, scoring as sc  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402

H, K = (0, 1, 3), 4
MARKER = rc.D / "HOLDOUT_SCORED"
LATE = [ak.PHASES.index("Late-cycle"), ak.PHASES.index("Recession")]


def main():
    assert not MARKER.exists(), f"the holdout was already scored ({MARKER.read_text().strip()})"
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    settled = today - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)

    idx_h, Ph, bh = ensemble_inputs(rc.D / "holdout_cycle_direct.csv", store)
    dh = pd.read_csv(rc.D / "holdout_cycle_direct.csv", index_col=0, parse_dates=True)
    idx_d, Pd, _ = ensemble_inputs(rc.D / "eval_cycle_dev_realtime.csv", store)
    # calibration map walk-forward over development + holdout forecasts (all known in real time)
    allidx = idx_d.append(idx_h)
    Qall, log = cal.walk_forward(allidx, {h: np.vstack([Pd[h], Ph[h]]) for h in H}, label_fn(store))
    n_d = len(idx_d)
    P = {"Ensemble 50/50 (champion)": Ph,
         "Ensemble, recalibrated (rejected on dev)": {h: Qall[h][n_d:] for h in H},
         "Direct": {h: rc.probs(dh, h) for h in H},
         "Persistence": bh["Persistence (real-time)"],
         "Climatology": bh["Climatology (real-time)"]}
    tgt = {h: idx_h + pd.offsets.MonthEnd(h) if h else idx_h for h in H}

    def run(limit):
        m = np.array(tgt[3] <= limit)
        idx = idx_h[m]
        Y = {h: np.array([ak.PHASES.index(key[t]) for t in tgt[h][m]]) for h in H}
        loss = {n: sum(sc.WEIGHTS[h] * -np.log(np.maximum(P[n][h][m][np.arange(m.sum()), Y[h]], 0.002)) for h in H)
                for n in P}
        k0 = {h: key.reindex(tgt[h][m]).to_numpy() for h in H}
        trans = {h: (k0[h] != key.reindex(tgt[h][m] - pd.offsets.MonthEnd(3)).to_numpy())
                 | (k0[h] != key.reindex(tgt[h][m] + pd.offsets.MonthEnd(3)).to_numpy()) for h in H}
        clim = loss["Climatology"].mean()
        rows = {}
        for n in P:
            Pm = {h: P[n][h][m] for h in H}
            per = {h: -np.log(np.maximum(Pm[h][np.arange(m.sum()), Y[h]], 0.002)) for h in H}
            r = {f"LL h{h}": float(per[h].mean()) for h in H}
            r["weighted"] = float(loss[n].mean())
            r["skill vs climatology"] = 1 - r["weighted"] / clim
            r["hit h0"] = float(np.mean(Pm[0].argmax(1) == Y[0]))
            r["hit h1"] = float(np.mean(Pm[1].argmax(1) == Y[1]))
            r["two-way hit h1"] = float(np.mean((Pm[1][:, LATE].sum(1) > 0.5) == np.isin(Y[1], LATE)))
            ece = [sc.ece_one_vs_rest(Pm[1][:, k], (Y[1] == k).astype(float)) for k in range(K)]
            r["ECE h1 by phase"] = dict(zip(ak.PHASES, ece))
            r["worst ECE h1"] = max(ece)
            r["mean forecast h1"] = dict(zip(ak.PHASES, Pm[1].mean(0).tolist()))
            r["transition"] = float(sum(sc.WEIGHTS[h] * per[h][trans[h]].mean() for h in H)) if trans[1].any() else None
            r["stable"] = float(sum(sc.WEIGHTS[h] * per[h][~trans[h]].mean() for h in H))
            if n != "Ensemble 50/50 (champion)":
                dm = sc.diebold_mariano(loss["Ensemble 50/50 (champion)"], loss[n], h=3)
                r["DM champion minus this"], r["p"] = dm["mean_diff"], dm["p_value"]
            for a, b in (("2015", "2019"), ("2020", "2021"), ("2022", "2024")):
                s = (idx >= a) & (idx <= f"{b}-12-31")
                r[f"{a}-{b}"] = float(loss[n][s].mean()) if s.any() else None
            rows[n] = r
        return {"decision months": [str(idx[0].date()), str(idx[-1].date()), int(m.sum())],
                "observed h1": dict(zip(ak.PHASES, np.bincount(Y[1], minlength=K).tolist())),
                "transition share h1": float(trans[1].mean()),
                "ECE noise band h1 (champion)": ece_noise_band(P["Ensemble 50/50 (champion)"][1][m]),
                "models": rows}

    res = {"scored on": str(today.date()), "labels settled through": str(settled.date()),
           "main: targets settled": run(settled),
           "sensitivity: targets <= 2022-09 (published OECD dates only)": run(ak.OECD_LAST_MONTH + pd.offsets.MonthEnd(0)),
           "calibration fits": [(str(d.date()), n, t) for d, n, t in log if d >= idx_h[0]]}
    preserve(rc.D / "holdout_cycle_scores.json").write_text(json.dumps(res, indent=1, default=float))
    MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    for part in ("main: targets settled", "sensitivity: targets <= 2022-09 (published OECD dates only)"):
        r = res[part]
        print(f"\n== {part}  {r['decision months']}  observed h1 {r['observed h1']}  noise band {r['ECE noise band h1 (champion)']}")
        t = pd.DataFrame({n: {k: v for k, v in x.items() if not isinstance(v, dict)} for n, x in r["models"].items()}).T
        print(t.round(3).to_string())
        print(pd.DataFrame({n: x["ECE h1 by phase"] for n, x in r["models"].items()}).T.mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
