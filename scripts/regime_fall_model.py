"""Walk-forward run and scoring of the fall model (regime_model/fall_model.py; spec and pass rule there).

    python scripts/regime_fall_model.py            development 1973-2014, writes fall_model_dev.json
    python scripts/regime_fall_model.py --period2  2015-2024, once (refuses a second run), writes fall_model_2015_2024.json
Forecasts for every month are produced in one pass (each uses only data known at its date); the --period2
flag only decides which months are scored.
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
from regime_calibrate_cycle import ece_noise_band, ensemble_inputs  # noqa: E402
from regime_model import answer_keys as ak, fall_model as fm, scoring as sc  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402

SEED = 20261204
MARKER = rc.D / "FALL_MODEL_PERIOD2_SCORED"


def data():
    store = PointInTimeStore(); today = pd.Timestamp.today().normalize()
    f = mt.french()
    tr = fm.total_return_index(f["eq_xs"], f["rf"])
    m = {s: ak.to_month_end(store.as_of(s, today)) for s in ("GS10", "TB3MS", "BAA")}
    X = fm.market_features(tr, m["GS10"], m["TB3MS"], m["BAA"])
    vix = pd.read_csv(rc.D / "market" / "VIXCLS.csv", parse_dates=["date"]).set_index("date")["value"].astype(float)
    X["vix"] = vix.resample("ME").last().reindex(X.index)
    sig = []
    for fn in ("eval_cycle_dev_realtime.csv", "holdout_cycle_direct.csv"):
        idx, P, _ = ensemble_inputs(rc.D / fn, store)
        sig.append(pd.Series(P[1][:, 2] + P[1][:, 3], index=idx))
    X["macro_D"] = pd.concat(sig).reindex(X.index)
    return X, fm.events(tr), f


def walk_forward(X, E, cols, start, end, label):
    dates = X.loc[start:end].index
    out, model = {}, None
    for d in dates:
        if model is None or d.month == 1:
            cut = d - pd.offsets.MonthEnd(fm.WINDOW)
            T = X.loc[fm.FEATURE_START:cut, list(cols)].join(E.rename("E")).dropna()
            if label == "Climatology":
                model = T["E"].mean()
            else:
                model = fm.fit_logit(T[list(cols)].to_numpy(), T["E"].to_numpy(), SEED)
        x = X.loc[d, list(cols)].to_numpy(float)
        if label == "Climatology":
            out[d] = min(max(model, fm.FLOOR), 1 - fm.FLOOR)
        elif np.isnan(x).any():
            out[d] = np.nan
        else:
            out[d] = fm.predict_logit(model, x)
    return pd.Series(out, name=label)


def score(P: pd.DataFrame, E: pd.Series, f, ref="Market model"):
    P = P.dropna(); y = E.reindex(P.index).to_numpy()
    loss = {c: -(y * np.log(P[c]) + (1 - y) * np.log(1 - P[c])).to_numpy() for c in P}
    res = {"months": [str(P.index[0].date()), str(P.index[-1].date()), len(P)], "event rate": float(y.mean()),
           "episodes": int(((y == 1) & (np.r_[0, y[:-1]] == 0)).sum()), "models": {}}
    for c in P:
        r = {"log loss": float(loss[c].mean()), "brier": float(np.mean((P[c] - y) ** 2)),
             "skill vs climatology": float(1 - loss[c].mean() / loss["Climatology"].mean()),
             "ECE": sc.ece_one_vs_rest(P[c].to_numpy(), y), "mean forecast": float(P[c].mean())}
        if c != ref:
            dm = sc.diebold_mariano(loss[ref], loss[c], h=3)
            r[f"DM {ref} minus this"], r["p"] = dm["mean_diff"], dm["p_value"]
        res["models"][c] = r
    p = P[ref].to_numpy()
    sims = np.random.default_rng(0).random((2000, len(p))) < p
    eces = [sc.ece_one_vs_rest(p, s.astype(float)) for s in sims]
    res["ECE noise band (market model)"] = {"median": float(np.median(eces)), "p95": float(np.quantile(eces, 0.95))}
    R = mt.returns(); R.index = R.index - pd.offsets.MonthEnd(1)
    Rs = R.reindex(P.index).dropna(subset=["tsy_tot", "eq_xs"])
    res["strategy: model (P >= 0.20 defensive)"] = mt.strategy(P.loc[Rs.index, ref].to_numpy() >= fm.DEFENSIVE_AT, Rs)
    tr = (1 + f["eq_xs"] + f["rf"]).cumprod(); trend = (tr / tr.rolling(10).mean() - 1).reindex(Rs.index)
    res["strategy: trend rule"] = mt.strategy(trend.to_numpy() < 0, Rs)
    res["strategy: static 60/40"] = mt.strategy(np.zeros(len(Rs), bool), Rs)
    m, s6 = res["models"], res["strategy: model (P >= 0.20 defensive)"]
    st = res["strategy: static 60/40"]
    res["pass rule"] = {"(1) skill > 0, DM p < 0.05 vs climatology": bool(m[ref]["skill vs climatology"] > 0 and m["Climatology"]["p"] < 0.05),
                        "(2) beats trend-only log loss": bool(m[ref]["log loss"] < m["Trend only"]["log loss"]),
                        "(3) smaller drawdown, Sharpe >= 60/40": bool(s6["max drawdown"] > st["max drawdown"] and s6["sharpe"] >= st["sharpe"])}
    res["pass rule"]["passes"] = all(res["pass rule"].values())
    return res


def main(period2: bool):
    if period2:
        assert not MARKER.exists(), "2015-2024 was already scored for the fall model"
    X, E, f = data()
    start, end = ("2015-01-31", "2024-09-30") if period2 else (str(fm.FIRST_FORECAST.date()), "2014-12-31")
    P = pd.concat([walk_forward(X, E, fm.FEATURES, start, end, "Market model"),
                   walk_forward(X, E, ("trend",), start, end, "Trend only"),
                   walk_forward(X, E, ("spread",), start, end, "Spread only"),
                   walk_forward(X, E, ("trend",), start, end, "Climatology")], axis=1)
    res = {"main": score(P, E, f)}
    a0 = "1992-01-31" if not period2 else start
    A = pd.concat([walk_forward(X, E, fm.FEATURES, a0, end, "Market model"),
                   walk_forward(X, E, fm.FEATURES + ("vix", "macro_D"), a0, end, "Market + VIX + macro"),
                   walk_forward(X, E, ("macro_D",), a0, end, "Macro only"),
                   walk_forward(X, E, ("trend",), a0, end, "Trend only"),
                   walk_forward(X, E, ("trend",), a0, end, "Climatology")], axis=1)
    res["add-on test (1992 onward)"] = score(A, E, f)
    name = "fall_model_2015_2024.json" if period2 else "fall_model_dev.json"
    preserve(rc.D / name).write_text(json.dumps(res, indent=1, default=float))
    pd.concat([P, A.add_prefix("addon: ")], axis=1).join(E.rename("event")).to_csv(preserve(rc.D / name.replace(".json", "_forecasts.csv")))
    if period2:
        MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main("--period2" in sys.argv)
