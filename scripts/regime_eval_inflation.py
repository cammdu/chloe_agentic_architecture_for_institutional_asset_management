"""Walk-forward evaluation of the US inflation filter on the development window only (1980-2014).

The 2015-2026 holdout stays sealed until the whole design is frozen; this script refuses to score it.
Each January the parameters are refitted on data known then (switch labels lagged 24 months); each
month-end the filter runs on core PCE as published on that date. Scores: log loss at h = 0, 1, 3 and
the pre-registered weighted score 0.2 L0 + 0.5 L1 + 0.3 L3, against climatology (expanding share of
High months among labels known at the decision date).
Default: version 2 filter (local linear trend on monthly annualised core PCE, Chloe 2 Dec 2026).
--v1 scores the version 1 filter (local level on the 12-month rate) for the record.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from regime_model import answer_keys as ak  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from regime_model import inflation_switches as isw  # noqa: E402
from regime_model.inflation_filter import (InflationParams, TrendParams, filter_inflation,  # noqa: E402
                                           filter_inflation_trend, first_print_yoy, fit_local_level,
                                           fit_local_trend, monthly_annualised, revision_variance_of_yoy)
from regime_model.pit_data import PointInTimeStore  # noqa: E402

DEV_START, DEV_END = pd.Timestamp("1980-01-31"), pd.Timestamp("2014-12-31")
HOLDOUT_START = pd.Timestamp("2015-01-31")
WEIGHTS = {0: 0.2, 1: 0.5, 3: 0.3}
SEED = 20261202


def main(end: pd.Timestamp = DEV_END, v1: bool = False) -> None:
    assert end < HOLDOUT_START, "the 2015-2026 holdout is sealed"
    store = PointInTimeStore()
    today = pd.Timestamp.today().normalize()
    us_final = ak.yoy(store.as_of("PCEPILFE", today))
    key = ak.inflation_key(us_final)                                       # hindsight truth
    g7_final = {c: ak.to_month_end(store.as_of(f"CPGRLE01{c}M659N", today)) for c in ["CA", "GB", "DE", "FR", "IT", "JP"]}

    # Revision noise of a first-printed 12-month rate, measured over the whole ALFRED era (Aug 2000 on).
    # Known limitation: for decision dates before ~2002 this noise variance uses later data (a
    # hindsight estimate of a noise parameter, never of a signal), as approved for the hybrid design.
    s2_rev = revision_variance_of_yoy(first_print_yoy(store.history("PCEPILFE"), ak.yoy), us_final)
    # version 2: the same for a first-printed monthly annualised rate
    s2_rev_m = revision_variance_of_yoy(first_print_yoy(store.history("PCEPILFE"), monthly_annualised),
                                        monthly_annualised(store.as_of("PCEPILFE", today)))
    print("s2_rev", round(s2_rev, 4), "s2_rev_m", round(s2_rev_m, 4), flush=True)
    rows, params = [], None
    for d in pd.date_range(DEV_START, end, freq="ME"):
        x = ak.yoy(store.as_of("PCEPILFE", d))
        x = x[x.index < d]                                                 # only months fully published
        ym = monthly_annualised(store.as_of("PCEPILFE", d))
        ym = ym[(ym.index < d) & (ym.index >= pd.Timestamp("1960-01-31"))]
        if params is None or d.month == 1:
            cutoff = d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)
            pis = {"US": us_final[us_final.index <= cutoff]}
            pis.update({c: s[s.index <= cutoff] for c, s in g7_final.items() if (s.index <= cutoff).sum() > 120})
            up = isw.fit_switch_model(isw.switch_rows(pis, "up"), "up", seed=SEED, n_iter=4000, burn=1000, thin=5)
            dn = isw.fit_switch_model(isw.switch_rows(pis, "down"), "down", seed=SEED, n_iter=4000, burn=1000, thin=5)
            if v1:
                ll = fit_local_level(x, seed=SEED, n_iter=1500, burn=500, thin=5, extra_obs_var=s2_rev)
                params = InflationParams.from_posteriors(ll, up, dn, n_draws=200, s2_rev=s2_rev)
            else:
                lt = fit_local_trend(ym, seed=SEED, n_iter=1000, burn=300, thin=5, extra_obs_var=s2_rev_m)
                params = TrendParams.from_posteriors(lt, up, dn, n_draws=140, s2_rev=s2_rev_m)
            print(d.date(), "refit", flush=True)
        if v1:
            probs = filter_inflation(x, params, d, horizons=tuple(WEIGHTS))
        else:
            res = filter_inflation_trend(ym, params, d, horizons=tuple(WEIGHTS))
            probs = res["high"]
        known = key[key.index <= d - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
        clim = float(np.clip(known.mean(), 0.002, 0.998))
        rec = {"date": d}
        for h, p in probs.items():
            target = d + pd.offsets.MonthEnd(h) if h else d
            y = key.get(target)
            rec[f"p_high_h{h}"] = p
            rec[f"y_h{h}"] = y
            rec[f"ll_h{h}"] = -np.log(p if y == 1 else 1 - p)
            rec[f"ll_clim_h{h}"] = -np.log(clim if y == 1 else 1 - clim)
        if not v1:
            rec.update(p_rising=res["rising"], level=res["level"], level_sd=res["level_sd"], trend=res["trend"])
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("date")
    out = Path("data/regime_model/eval_inflation_dev_v1.csv" if v1 else "data/regime_model/eval_inflation_dev.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(preserve(out))
    for name in ("ll", "ll_clim"):
        per_h = {h: df[f"{name}_h{h}"].mean() for h in WEIGHTS}
        print(name, {h: round(v, 3) for h, v in per_h.items()}, "weighted", round(sum(WEIGHTS[h] * per_h[h] for h in WEIGHTS), 3))


if __name__ == "__main__":
    main(v1="--v1" in sys.argv)
