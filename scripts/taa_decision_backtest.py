"""Backtest the monthly TAA decision step (taa_inputs/decision.py) with the config's IPS values (locked 4 Dec 2026).
    python scripts/taa_decision_backtest.py            1973-2014, in-sample context (signals were chosen on this period)
    python scripts/taa_decision_backtest.py --period2  2015-01..2024-11, scored once (marker file refuses a second run)
For --period2 the loop still starts in 1973 so holdings, the 3-month review clock and the forecast z-score history
carry over exactly as they would have live; only months from 2015-01 on are scored.
Pre-registered pass rule for --period2 (fixed before running): the TAA step, net of costs, must have
Sharpe >= static 60/40 Sharpe AND a shallower maximum drawdown than static 60/40. The plain trend rule is reported for context.
This tests a 2-asset (stocks/10y Treasuries, T-bills as cash) SAA, not Ang's 18-asset SAA. Holdings drift with returns between decisions.
Compared with static 60/40 (rebalanced monthly) and the plain trend rule (60/30 stocks, monthly).
Writes data/regime_model/taa_decision_dev.json and the monthly decisions as CSV (archived, never overwritten)."""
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
from regime_model.results_archive import preserve  # noqa: E402
from taa_inputs import decision as dc, overlay as ov  # noqa: E402


def stats(r, rf):
    xs = r - rf; wealth = np.cumprod(1 + r)
    return {"ann return": float(wealth[-1] ** (12 / len(r)) - 1), "ann vol": float(np.std(r) * np.sqrt(12)),
            "sharpe": float(xs.mean() / xs.std() * np.sqrt(12)),
            "max drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1))}


MARKER = rc.D / "TAA_DECISION_PERIOD2_SCORED"


def run_loop(cfg, X, R, f, A, y12, dates):
    """The monthly decision loop (unchanged logic, moved here so live tracking can reuse it).
    Returns the decided months that have a next-month return, their portfolio returns, and the decision for the
    last date even when its next-month return is not yet known (for live tracking)."""
    tr = (1 + f["eq_xs"] + f["rf"]).cumprod(); trend = tr / tr.rolling(10).mean() - 1
    saa = np.array([cfg["saa_weights"]["value"][k] for k in dc.ASSETS])
    review = cfg["signals"]["equity_trend"]["review_every_months"]
    w = saa.copy(); s_eq = 0.0; model = None; diffs = []; rows = []; port = []
    for i, d in enumerate(dates):
        if model is None or d.month == 1:
            T = X.loc[fm.FEATURE_START:d - pd.offsets.MonthEnd(12), list(fm.FEATURES)].join(y12.rename("y")).dropna()
            model, mean = rm.fit(T[list(fm.FEATURES)].to_numpy(), T["y"].to_numpy()), T["y"].mean()
        diff = rm.predict(model, X.loc[d, list(fm.FEATURES)].to_numpy(float)) - mean
        z = diff / np.std(diffs) if len(diffs) >= 24 else 0.0
        diffs.append(diff)
        s_dur = float(np.clip(z / 2, -1, 1))
        if i % review == 0:
            s_eq = -1.0 if trend[d] < 0 else 0.0
        hist = A.loc[:d].iloc[-cfg["risk_model"]["window_months"]:].to_numpy()
        Sigma = dc.risk_model(hist, cfg["risk_model"]["shrink_to_diagonal"])
        out = dc.decide(w, saa, s_eq, s_dur, Sigma, cfg)
        w_new = np.array(out["new_holdings"])
        nxt = d + pd.offsets.MonthEnd(1)
        if nxt not in A.index:
            return rows, port, {"date": d, "w_now": w, "s_eq": s_eq, "s_dur": s_dur, **out}
        r_next = A.loc[nxt].to_numpy()
        port.append((float(w_new @ r_next - out["cost"]), float(R.loc[nxt, "rf"])))
        grown = w_new * (1 + r_next); w = grown / grown.sum()
        rows.append({"date": d, **{f"w_{k}": v for k, v in zip(dc.ASSETS, w_new)}, "s_eq": s_eq, "s_dur": s_dur,
                     "te": out["tracking_error"], "traded": float(np.abs(out["trade"]).sum() / 2), "reasons": "; ".join(out["reasons"])})
    return rows, port, None


def main(period2):
    if period2:
        assert not MARKER.exists(), "2015-2024 was already scored for the TAA decision step"
    cfg = dc.load_config()
    X, _, f = data()
    R = mt.returns()
    A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
    y12 = R["tsy_xs"].rolling(12).sum().shift(-12)
    dates = X.loc[fm.FIRST_FORECAST:"2024-11-30" if period2 else "2014-12-31"].index
    rows, port, _ = run_loop(cfg, X, R, f, A, y12, dates)
    D = pd.DataFrame(rows).set_index("date")
    r, rf = np.array([p[0] for p in port]), np.array([p[1] for p in port])
    if period2:
        keep = D.index >= "2015-01-31"
        D, r, rf = D[keep], r[keep], rf[keep]
    S = A.copy(); S.index = S.index - pd.offsets.MonthEnd(1); S = S.reindex(D.index)
    n = len(D)
    res = {"window": [str(D.index[0].date()), str(D.index[-1].date()), n],
           "placeholders in use": [k for k, v in {**cfg["risk_budget"], "saa_weights": cfg["saa_weights"],
                                   "costs": cfg["costs_bp_per_unit_traded"], "no_trade_band": cfg["no_trade_band"]}.items()
                                   if "PLACEHOLDER" in v["source"]],
           "TAA decision step": {**stats(r, rf), "months trading": int((D["traded"] > 0).sum()),
                                 "turnover per year": float(D["traded"].sum() * 12 / n), "mean TE": float(D["te"].mean()),
                                 "months de-risked": int((D["s_eq"] < 0).sum()), "mean equity weight": float(D["w_equity"].mean())},
           "static 60/40": ov.backtest(np.full(n, 0.6), np.ones(n), S["equity"].to_numpy(), S["treasury_10y"].to_numpy(), S["tbills"].to_numpy()),
           "trend rule (60/30, monthly)": ov.backtest(ov.equity_weight(trend.reindex(D.index).to_numpy()), np.ones(n), S["equity"].to_numpy(), S["treasury_10y"].to_numpy(), S["tbills"].to_numpy())}
    name = "taa_decision_2015_2024" if period2 else "taa_decision_dev"
    if period2:
        t, b = res["TAA decision step"], res["static 60/40"]
        res["pass rule"] = "Sharpe >= static 60/40 AND max drawdown shallower than static 60/40 (net of costs)"
        res["pass"] = bool(t["sharpe"] >= b["sharpe"] and t["max drawdown"] > b["max drawdown"])
        res["scope"] = "2-asset SAA (60/40 stocks/10y Treasuries), not Ang's 18-asset SAA"
    preserve(rc.D / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    D.to_csv(preserve(rc.D / f"{name}_months.csv"))
    if period2:
        MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main("--period2" in sys.argv)
