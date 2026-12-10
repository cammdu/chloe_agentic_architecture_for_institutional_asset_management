"""Live paper-tracking (Chloe, 4 Dec 2026). Run once a month, early in the month:

    python scripts/live_track.py [--log-dir /mnt/project-files/live_tracking]

At the last completed month end d it logs, using only data as published today:
    regime_ensemble   the frozen cycle champion: 50/50 real-time direct model + real-time persistence,
                      P(phase) for h = 0, 1, 3 months (same seed and sampler settings as the holdout run)
    taa_2asset        the locked 2-asset TAA decision step (taa_inputs/config.json + decision.py, as scored on
                      2015-2024): signals, target, trade, holdings for month d+1, tracking error, reasons
    taa_v2_us_2asset  volatility + trend TAA v2 (vol_trend_v2.py, config_v2.json), added 4 Dec 2026, applied to the same
                      US equity / 10y Treasury / cash portfolio (60/40); holdings simulated from 1973 with the same data
    fx_g10            currency carry + momentum sleeve (taa_inputs/fx.py, config_fx.json), added 8 Dec 2026 after it passed
                      its one-shot test; weights per currency for month d+1 at the tested size (each sleeve 5% vol).
                      Live data rule: FRED H.10 spot must have a value in the last 7 days of month d; OECD rates are
                      published with a lag, so the latest rate is carried forward up to 2 months (live only).
                      `--fx-only` logs and scores just this entry; it uses no API key (fredgraph CSV downloads).
Then it scores every earlier logged entry whose outcome is now known:
    taa_*             month d+1 return of the logged holdings (net of cost) vs the SAA (60/40, rebalanced monthly)
    regime_ensemble   log loss of the logged probability on the phase, once the real-time key has settled that month
                      (label lag answer_keys.LABEL_LAG_MONTHS, so the first regime scores arrive about two years on)

Both logs are APPEND-ONLY CSVs: rows are only ever added; a (decision_date, model) pair that is already logged is
never written again, and a score is written once. Nothing is recomputed in place.

Data note: the Ken French files cannot be refreshed from the cloud container and end in Dec 2024. After that, the
US equity return is the S&P 500 PRICE return from FRED (SP500, month end; no dividends, about -0.1%/month vs total
return) and the 1-month bill is TB3MS / 12. Re-scoring with French data later would go in a NEW file, never here.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
import regime_money_test as mt  # noqa: E402
from regime_model import answer_keys as ak, cycle_direct as cd, cycle_factor as cf, inputs  # noqa: E402
from regime_model import fall_model as fm  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.realtime_key import realtime_cycle_key  # noqa: E402
from taa_inputs import decision as dc  # noqa: E402

SEED = 20261202
H = (0, 1, 3)
MARKET = rc.D / "market"
REFRESH = ("DGS10", "DBAA", "DTB3", "VIXCLS", "SP500", "TB3MS")
DECISIONS, SCORES = "decisions.csv", "scores.csv"


def refresh_market():
    import os
    key = os.environ["FRED_API_KEY"]
    for s in REFRESH:
        obs = requests.get("https://api.stlouisfed.org/fred/series/observations",
                           params={"series_id": s, "api_key": key, "file_type": "json"}, timeout=120).json()["observations"]
        (MARKET / f"{s}.csv").write_text("date,value\n" + "".join(f"{o['date']},{o['value']}\n" for o in obs if o["value"] != "."))


_french_file = mt.french


def french_spliced():
    f = _french_file()
    px = pd.read_csv(MARKET / "SP500.csv", na_values=".", parse_dates=["date"]).dropna().set_index("date")["value"]
    px = px.resample("ME").last()
    tb = pd.read_csv(MARKET / "TB3MS.csv", na_values=".", parse_dates=["date"]).dropna().set_index("date")["value"]
    tb = tb.resample("ME").last() / 100 / 12
    after = px.pct_change().loc[f.index[-1]:].iloc[1:].dropna()
    ext = pd.DataFrame({"eq_xs": after - tb.reindex(after.index), "rf": tb.reindex(after.index)}).dropna()
    return pd.concat([f, ext])


def decision_date(today):
    return (today - pd.offsets.MonthEnd(1)).normalize()


def taa_2asset(d):
    import taa_decision_backtest as tb
    cfg = dc.load_config()
    X, _, f = tb.data()
    R = mt.returns()
    A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
    y12 = R["tsy_xs"].rolling(12).sum().shift(-12)
    assert d in X.index and d in A.index, f"data for {d.date()} not yet available"
    dates = X.loc[fm.FIRST_FORECAST:d].index
    _, _, last = tb.run_loop(cfg, X, R, f, A, y12, dates)
    assert last is not None and last["date"] == d
    out = {"s_eq": last["s_eq"], "s_dur": last["s_dur"], "assets": list(dc.ASSETS),
           "saa": [cfg["saa_weights"]["value"][k] for k in dc.ASSETS], "holdings_before": np.round(last["w_now"], 6).tolist(),
           "target": np.round(last["target"], 6).tolist(), "trade": np.round(last["trade"], 6).tolist(),
           "new_holdings": np.round(last["new_holdings"], 6).tolist(), "tracking_error": last["tracking_error"],
           "cost": last["cost"], "reasons": last["reasons"]}
    return out, A


def taa_v2(d, A):
    import taa_v2_backtest as vb
    from taa_inputs import vol_trend_v2 as v2
    cfg = v2.load_config()
    X = pd.DataFrame({"equity": A["equity"] - A["tbills"], "treasury_10y": A["treasury_10y"] - A["tbills"]})
    classes = {"equity": "equity", "treasury_10y": "rates"}
    w0 = cfg["universes"]["live_us_2asset"]["saa_weights"]
    saa_fn = lambda inv: np.array([w0["equity"], w0["treasury_10y"]])          # both always investable here
    costs = np.array([cfg["costs_bp_per_unit_traded"]["value"][c] for c in classes.values()] + [0]) / 1e4
    _, last = vb.simulate(X, classes, saa_fn, cfg, X.loc["1973-01-31":d].index, costs, "both", live=True)
    assert last is not None and last["date"] == d
    last.pop("date")
    # scoring needs returns per asset in A's columns: map cash to T-bills
    last["assets"] = ["equity", "treasury_10y", "tbills"]
    return last


def regime(d, store):
    """As in regime_holdout_forecasts.py: models refitted each January on data known then, forecast with data at d.
    (ALFRED vintages make the January fit reproducible from any later date.)"""
    j = pd.Timestamp(d.year, 1, 31)
    fp = cf.fit_factor(inputs.factor_growth(store, j), seed=SEED, n_iter=1000, burn=300, thin=5)
    ej, _ = inputs.cycle_evidence(store, j, fp)
    final_usrec = store.as_of("USREC", pd.Timestamp.today().normalize())
    rk = realtime_cycle_key(store, j, final_usrec)["phase"]
    labels = rk[rk.index <= j - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
    cp = cd.fit_direct(cd.feature_frame(ej, inputs.drivers(store, j)), labels, seed=SEED, n_iter=1000, burn=300, thin=5)
    e, _ = inputs.cycle_evidence(store, d, fp)
    probs = cd.forecast(cd.feature_frame(e, inputs.drivers(store, d)), cp, d + pd.offsets.MonthEnd(0), horizons=H)
    pers = rc.realtime_benchmarks(pd.DatetimeIndex([d]), store)["Persistence (real-time)"]
    return {"phases": list(ak.PHASES),
            **{f"h{h}": (0.5 * np.asarray(probs[h]) + 0.5 * pers[h][0]).round(6).tolist() for h in H},
            **{f"direct_h{h}": np.asarray(probs[h]).round(6).tolist() for h in H},
            **{f"persistence_h{h}": pers[h][0].round(6).tolist() for h in H}}


def fx_live(d):
    """Weights of the FX sleeve decided at month end d, from data as published today."""
    import taa_fx_backtest as tfx
    from taa_inputs import fx
    cfg = fx.load_config()
    tfx.download(cfg, force=True)
    S, R, r_us = fx.load(cfg)
    last_obs = {c: fx._series(d_["spot"]).index.max() for c, d_ in cfg["currencies"].items()}
    assert max(last_obs.values()) >= d - pd.Timedelta(days=7), f"spot data for {d.date()} not yet published"
    idx = S.index.union(pd.DatetimeIndex([d]))
    R, r_us = R.reindex(idx).ffill(limit=2), r_us.reindex(idx).ffill(limit=2)
    S = S.reindex(idx)
    x = fx.excess_returns(S, R, r_us)
    carry, mom = fx.signals(x, R, r_us, cfg["momentum_months"])
    w, inv = fx.weights_at(x, carry, mom, cfg, d)
    assert w is not None, "fewer than min_currencies investable"
    return {"currencies": list(x.columns), "weights": w.round(6).tolist(), "investable": inv,
            "carry": carry.loc[d].round(6).tolist(), "mom12": mom.loc[d].round(6).tolist(),
            "gross_leverage": float(np.abs(w).sum()), "net_usd": float(w.sum()),
            "rate_month_used": str(R.loc[:d].dropna(how="all").index.max().date())}, (S, R, r_us)


def fx_score(log_dir, today, data):
    from taa_inputs import fx
    S, R, r_us = data
    x = fx.excess_returns(S, R, r_us)
    done = {(r["decision_date"], r["model"], r["item"]) for r in read(log_dir / SCORES)}
    cost = fx.load_config()["costs_bp_per_unit_traded"]["value"] / 1e4
    rows = [r for r in read(log_dir / DECISIONS) if r["model"] == "fx_g10"]
    prev = None
    for r in rows:
        d = pd.Timestamp(r["decision_date"]); p = json.loads(r["payload"]); nxt = d + pd.offsets.MonthEnd(1)
        w = pd.Series(p["weights"], index=p["currencies"])
        if (r["decision_date"], "fx_g10", "next_month") not in done and nxt in x.index and x.loc[nxt, w.index].notna().all():
            tc = cost * float(np.abs(w - (prev if prev is not None else 0 * w)).sum())
            append(log_dir / SCORES, {"scored_at": str(today.date()), "decision_date": r["decision_date"], "model": "fx_g10",
                                      "item": "next_month", "value": json.dumps({"month": str(nxt.date()),
                                      "ret": float(w @ x.loc[nxt, w.index]) - tc, "cost": tc})})
        prev = w


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def score(log_dir, A, store, today):
    done = {(r["decision_date"], r["model"], r["item"]) for r in read(log_dir / SCORES)}
    rk = None
    for r in read(log_dir / DECISIONS):
        d = pd.Timestamp(r["decision_date"]); p = json.loads(r["payload"])
        if r["model"].startswith("taa_"):
            nxt = d + pd.offsets.MonthEnd(1)
            if (r["decision_date"], r["model"], "next_month") in done or nxt not in A.index:
                continue
            ret = A.loc[nxt, p["assets"]].to_numpy()
            r_taa = float(np.dot(p["new_holdings"], ret) - p["cost"]); r_saa = float(np.dot(p["saa"], ret))
            append(log_dir / SCORES, {"scored_at": str(today.date()), "decision_date": r["decision_date"], "model": r["model"],
                                      "item": "next_month", "value": json.dumps({"month": str(nxt.date()), "taa": r_taa,
                                      "saa": r_saa, "active": r_taa - r_saa, "equity_data": "SP500 price + TB3MS" if nxt.year >= 2025 else "French"})})
        elif r["model"] == "regime_ensemble":
            if rk is None:
                rk = realtime_cycle_key(store, today, store.as_of("USREC", today))["phase"]
                settled = rk[rk.index <= today - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)]
            for h in H:
                tgt = d + pd.offsets.MonthEnd(h) if h else d
                item = f"h{h}"
                if (r["decision_date"], r["model"], item) in done or tgt not in settled.index:
                    continue
                k = ak.PHASES.index(settled[tgt]); pk = max(p[item][k], 0.002)
                append(log_dir / SCORES, {"scored_at": str(today.date()), "decision_date": r["decision_date"], "model": r["model"],
                                          "item": item, "value": json.dumps({"target": str(tgt.date()), "phase": settled[tgt],
                                          "p": p[item][k], "log_loss": float(-np.log(pk))})})


def main():
    log_dir = Path(sys.argv[sys.argv.index("--log-dir") + 1]) if "--log-dir" in sys.argv else Path("/mnt/project-files/live_tracking")
    log_dir.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().normalize(); d = decision_date(today)
    version = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    logged = {(r["decision_date"], r["model"]) for r in read(log_dir / DECISIONS)}
    fxp, fxdata = fx_live(d)
    if (str(d.date()), "fx_g10") not in logged:
        append(log_dir / DECISIONS, {"logged_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                     "decision_date": str(d.date()), "model": "fx_g10", "code_version": version,
                                     "payload": json.dumps(fxp, default=float)})
        print("logged:", d.date(), "fx_g10", json.dumps(fxp, default=float)[:400])
    fx_score(log_dir, today, fxdata)
    if "--fx-only" in sys.argv:
        return
    refresh_market()
    mt.french = french_spliced                      # used by mt.returns() and the fall-model features
    store = PointInTimeStore(max_age_days=1)
    version = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    logged = {(r["decision_date"], r["model"]) for r in read(log_dir / DECISIONS)}
    taa, A = taa_2asset(d)
    entries = {"taa_2asset": taa, "taa_v2_us_2asset": taa_v2(d, A)}
    if (str(d.date()), "regime_ensemble") not in logged:
        entries["regime_ensemble"] = regime(d, store)
    for model, payload in entries.items():
        if (str(d.date()), model) in logged:
            print("already logged:", d.date(), model); continue
        append(log_dir / DECISIONS, {"logged_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
                                     "decision_date": str(d.date()), "model": model, "code_version": version,
                                     "payload": json.dumps(payload, default=float)})
        print("logged:", d.date(), model, json.dumps(payload, default=float)[:400])
    score(log_dir, A, store, today)


if __name__ == "__main__":
    main()
