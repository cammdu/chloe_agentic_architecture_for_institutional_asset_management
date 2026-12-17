"""Walk-forward evaluation of the cycle model on the development window only (1980-2014).

The 2015-2026 holdout stays sealed; this script refuses to score it. Each January the factor model and
the direct phase forecaster (cycle_direct.py) are refitted on data known then (labels lagged 24 months);
each month-end the forecast uses data as published on that date.
--markov scores the earlier Markov-switching model (cycle_model.py) instead, for the record.
--realtime trains each refit on the real-time cycle key as of the refit date (realtime_key.py; labels
<= refit - 24 months) instead of the final key, from 1992 (first GDP and potential GDP vintages).
--macro-only drops the market inputs (yield curve, Baa spread, NFCI) from the direct model and adds _macro to the
output name (Chloe, 17 Dec 2026). Forecasts are always scored against the final reference key. Output: data/regime_model/eval_cycle_dev.csv with phase
probabilities at h = 0, 1, 3, the key, and log losses vs climatology (expanding phase shares of labels
known at the decision date).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model import answer_keys as ak, cycle_direct as cd, cycle_factor as cf, cycle_model as cm, inputs  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.realtime_key import REALTIME_START, realtime_cycle_key  # noqa: E402

DEV_START, DEV_END = pd.Timestamp("1980-01-31"), pd.Timestamp("2014-12-31")
HOLDOUT_START = pd.Timestamp("2015-01-31")
WEIGHTS = {0: 0.2, 1: 0.5, 3: 0.3}
SEED = 20261202


def main(end: pd.Timestamp = DEV_END, markov: bool = False, realtime: bool = False, macro_only: bool = False) -> None:
    feats = cd.MACRO_FEATURES if macro_only else cd.FEATURES
    assert end < HOLDOUT_START, "the 2015-2026 holdout is sealed"
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    rows, fp, cp = [], None, None
    final_usrec = store.as_of("USREC", today)
    for d in pd.date_range(REALTIME_START if realtime else DEV_START, end, freq="ME"):
        if cp is None or d.month == 1:
            fp = cf.fit_factor(inputs.factor_growth(store, d), seed=SEED, n_iter=1000, burn=300, thin=5)
            e, fv = inputs.cycle_evidence(store, d, fp)
            train_key = realtime_cycle_key(store, d, final_usrec)["phase"] if realtime else key
            labels = train_key[train_key.index <= d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
            if markov:
                cp = cm.fit_cycle_model(e, inputs.drivers(store, d), labels, seed=SEED, n_iter=1000, burn=300, thin=5)
            else:
                cp = cd.fit_direct(cd.feature_frame(e, inputs.drivers(store, d), feats), labels, seed=SEED,
                                   n_iter=1000, burn=300, thin=5)
            print(d.date(), "refit", flush=True)
        e, fv = inputs.cycle_evidence(store, d, fp)
        if markov:
            probs, _ = cm.filter_cycle(e, fv, inputs.drivers(store, d), cp, d, horizons=tuple(WEIGHTS), n_draws=50)
        else:
            probs = cd.forecast(cd.feature_frame(e, inputs.drivers(store, d), feats), cp, d + pd.offsets.MonthEnd(0),
                                horizons=tuple(WEIGHTS))
        known = key[key.index <= d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
        clim = known.value_counts(normalize=True).reindex(ak.PHASES).fillna(0).to_numpy()
        clim = np.maximum(clim, 0.002); clim /= clim.sum()
        rec = {"date": d}
        for h, p in probs.items():
            target = d + pd.offsets.MonthEnd(h) if h else d
            y = key.get(target)
            j = ak.PHASES.index(y)
            for k, name in enumerate(ak.PHASES):
                rec[f"p_{name}_h{h}"] = p[k]
            rec[f"y_h{h}"] = y
            rec[f"ll_h{h}"] = -np.log(p[j])
            rec[f"ll_clim_h{h}"] = -np.log(clim[j])
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("date")
    out = Path("data/regime_model/eval_cycle_dev_markov.csv" if markov else
               "data/regime_model/eval_cycle_dev_realtime.csv" if realtime else "data/regime_model/eval_cycle_dev.csv")
    if macro_only:
        out = out.with_name(out.stem + "_macro.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(preserve(out))
    for name in ("ll", "ll_clim"):
        per_h = {h: df[f"{name}_h{h}"].mean() for h in WEIGHTS}
        print(name, {h: round(v, 3) for h, v in per_h.items()}, "weighted", round(sum(WEIGHTS[h] * per_h[h] for h in WEIGHTS), 3))


if __name__ == "__main__":
    main(markov="--markov" in sys.argv, realtime="--realtime" in sys.argv, macro_only="--macro-only" in sys.argv)
