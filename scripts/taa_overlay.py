"""Run the TAA overlay (taa_inputs/overlay.py; rules there).
    python scripts/taa_overlay.py            1973-2014 (context) and 1992-2014 (channel test)
    python scripts/taa_overlay.py --period2  2015-01..2024-11, once, only after Chloe's go-ahead
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
import regime_money_test as mt  # noqa: E402
from regime_fall_model import data  # noqa: E402
from regime_model import fall_model as fm, return_model as rm  # noqa: E402
from regime_calibrate_cycle import ensemble_inputs  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from taa_inputs import overlay as ov  # noqa: E402

MARKER = rc.D / "TAA_OVERLAY_PERIOD2_SCORED"


def signals(end):
    X, _, f = data()
    R = mt.returns()
    y_tsy = R["tsy_xs"].rolling(3).sum().shift(-3)
    dates = X.loc[fm.FIRST_FORECAST:end].index
    ft, fmean, model = {}, {}, None
    for d in dates:
        if model is None or d.month == 1:
            T = X.loc[fm.FEATURE_START:d - pd.offsets.MonthEnd(3), list(fm.FEATURES)].join(y_tsy.rename("y")).dropna()
            model, mean = rm.fit(T[list(fm.FEATURES)].to_numpy(), T["y"].to_numpy()), T["y"].mean()
        ft[d], fmean[d] = rm.predict(model, X.loc[d, list(fm.FEATURES)].to_numpy(float)), mean
    S = pd.DataFrame({"trend": X.loc[dates, "trend"], "f_tsy": pd.Series(ft), "f_mean": pd.Series(fmean)})
    store = PointInTimeStore()
    pr = []
    for fn in ("eval_cycle_dev_realtime.csv", "holdout_cycle_direct.csv"):
        idx, P, _ = ensemble_inputs(rc.D / fn, store)
        pr.append(pd.Series(P[1][:, 3], index=idx))
    S["p_rec"] = pd.concat(pr).reindex(dates)
    Rm = R.copy(); Rm.index = Rm.index - pd.offsets.MonthEnd(1)          # row d: returns of month d+1
    return S.join(Rm[["eq_xs", "rf", "tsy_tot"]]).dropna(subset=["eq_xs", "tsy_tot"])


def run(S):
    r_eq, r10, rb = (S["eq_xs"] + S["rf"]).to_numpy(), S["tsy_tot"].to_numpy(), S["rf"].to_numpy()
    n = len(S); w_t = ov.equity_weight(S["trend"].to_numpy()); s = ov.long_share(S["f_tsy"].to_numpy(), S["f_mean"].to_numpy())
    out = {"months": [str(S.index[0].date()), str(S.index[-1].date()), n],
           "static 60/40": ov.backtest(np.full(n, 0.6), np.ones(n), r_eq, r10, rb),
           "trend only": ov.backtest(w_t, np.ones(n), r_eq, r10, rb),
           "duration only": ov.backtest(np.full(n, 0.6), s, r_eq, r10, rb),
           "overlay (trend + duration)": ov.backtest(w_t, s, r_eq, r10, rb)}
    if S["p_rec"].notna().all():
        out["overlay + regime channel"] = ov.backtest(ov.regime_channel(w_t, S["p_rec"].to_numpy()), s, r_eq, r10, rb)
        out["months the channel binds"] = int(((S["p_rec"] >= ov.RECESSION_CAP_AT) & (w_t > ov.W_OFF)).sum())
    return out


def main(period2):
    if period2:
        assert not MARKER.exists(), "2015-2024 was already scored for the TAA overlay"
        S = signals("2024-11-30").loc["2015-01-31":]
        res = {"2015-2024": run(S)}
        o, b = res["2015-2024"]["overlay (trend + duration)"], res["2015-2024"]["static 60/40"]
        res["pass"] = bool(o["sharpe"] >= b["sharpe"] and o["max drawdown"] > b["max drawdown"])
        name = "taa_overlay_2015_2024.json"
    else:
        S = signals("2014-12-31")
        res = {"1973-2014 (in-sample, context)": run(S), "1992-2014 (channel test)": run(S.loc["1992-01-31":])}
        c = res["1992-2014 (channel test)"]; a, b = c["overlay + regime channel"], c["overlay (trend + duration)"]
        res["keep channel"] = bool(a["sharpe"] >= b["sharpe"] and a["max drawdown"] >= b["max drawdown"]
                                   and (a["sharpe"] > b["sharpe"] or a["max drawdown"] > b["max drawdown"]))
        name = "taa_overlay_dev.json"
    preserve(rc.D / name).write_text(json.dumps(res, indent=1, default=float))
    if period2:
        MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main("--period2" in sys.argv)
