"""Holdout forecasts for the frozen cycle champion, 2015-01 onward (Chloe, 4 Dec 2026: unseal and score once).

Same walk-forward procedure as `regime_eval_cycle.py --realtime`: each January the factor model and the
direct model are refitted on data known then, with training labels from the real-time cycle key as of the
refit date (labels <= refit - 24 months); each month-end the forecast uses data as published on that date.
This script writes probabilities only. It never reads the answer key, so running it reveals nothing about
holdout performance; scoring is done once, by `regime_score_holdout.py`, after the calibration step was frozen.
Output: data/regime_model/holdout_cycle_direct.csv (p_<phase>_h<h>, h = 0, 1, 3).
--macro-only drops the market inputs (yield curve, Baa spread, NFCI) and writes holdout_cycle_direct_macro.csv
(Chloe, 17 Dec 2026).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model import answer_keys as ak, cycle_direct as cd, cycle_factor as cf, inputs  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.realtime_key import realtime_cycle_key  # noqa: E402

HOLDOUT_START = pd.Timestamp("2015-01-31")
HORIZONS = (0, 1, 3)
SEED = 20261202          # same seed and sampler settings as the development run


def main(end: pd.Timestamp, macro_only: bool = False) -> None:
    feats = cd.MACRO_FEATURES if macro_only else cd.FEATURES
    store = PointInTimeStore()
    final_usrec = store.as_of("USREC", pd.Timestamp.today().normalize())
    rows, fp, cp = [], None, None
    for d in pd.date_range(HOLDOUT_START, end, freq="ME"):
        if cp is None or d.month == 1:
            fp = cf.fit_factor(inputs.factor_growth(store, d), seed=SEED, n_iter=1000, burn=300, thin=5)
            e, _ = inputs.cycle_evidence(store, d, fp)
            rk = realtime_cycle_key(store, d, final_usrec)["phase"]
            labels = rk[rk.index <= d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
            cp = cd.fit_direct(cd.feature_frame(e, inputs.drivers(store, d), feats), labels, seed=SEED,
                               n_iter=1000, burn=300, thin=5)
            print(d.date(), "refit", flush=True)
        e, _ = inputs.cycle_evidence(store, d, fp)
        probs = cd.forecast(cd.feature_frame(e, inputs.drivers(store, d), feats), cp, d + pd.offsets.MonthEnd(0),
                            horizons=HORIZONS)
        rec = {"date": d}
        for h, p in probs.items():
            for k, name in enumerate(ak.PHASES):
                rec[f"p_{name}_h{h}"] = p[k]
        rows.append(rec)
    out = Path("data/regime_model/holdout_cycle_direct_macro.csv" if macro_only else "data/regime_model/holdout_cycle_direct.csv")
    pd.DataFrame(rows).set_index("date").to_csv(preserve(out))
    print("wrote", out, len(rows), "months")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(pd.Timestamp(args[0]) if args else pd.Timestamp("2026-11-30"), macro_only="--macro-only" in sys.argv)
