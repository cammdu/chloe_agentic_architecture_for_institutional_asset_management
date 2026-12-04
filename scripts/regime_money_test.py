"""Money test (Chloe, 4 Dec 2026): do asset returns differ with what the cycle model says?

Spec written and committed before any result was computed.

Signal, known at month end d (real-time ensemble, 50/50 direct + persistence, as frozen in cycle_provisional.json):
    D_d = P(Late-cycle) + P(Recession) for month d + 1     "downturn risk"
    R_d = P(Recession) for month d + 1
Baseline signal: curve inverted at d, C_d = 1 if GS10_d - TB3MS_d < 0 (monthly averages, known at d).
Returns for month d + 1 (calendar month after the signal):
    equity excess   Mkt-RF from the Fama/French 3-factor file (CRSP value-weighted, total return), RF = 1-month T-bill
    Treasury excess 10-year par bond priced from DGS10 month-end yields, minus RF:
                    r = [P(y_1; coupon y_0, 10y - 1/12) - 100 + 100 y_0 / 12] / 100,  semiannual pricing
    credit excess   Baa minus duration-matched Treasury, from the month-end spread s = DBAA - DGS10:
                    r ~ s_0 / 12 - Dmod(DBAA_0, 20y) * (s_1 - s_0)      (approximation: Moody's Baa is ~20y+)
Windows: development 1992-01 to 2014-12 (signal months); the 2015-2024 period (holdout already scored once for the
cycle model) is reported separately as a second, out-of-sample period for the return relationship.

Pre-registered primary test: OLS of next-month equity excess return on D_d, slope b, Newey-West (3 lags) p-value.
    The regime layer earns its place if b < 0 with p < 0.05 on 1992-2014 and b < 0 again on 2015-2024.
Secondary (reported, not decisive; several tests, so read p-values with care):
    the same regression for Treasury excess (expect b > 0) and credit excess (expect b < 0); 3-month returns
    (overlapping, Newey-West 5 lags); R_d instead of D_d; D_d and C_d together (does the model add to the curve?);
    returns by fixed buckets of D (< 0.3, 0.3-0.5, >= 0.5);
    a timing rule: 60% equities / 40% Treasuries when D < 0.5, 30% / 70% when D >= 0.5, against static 60/40 and
    the same rule driven by C; 10bp cost per unit of weight traded; annualised return, volatility, Sharpe (excess
    over RF), max drawdown, switches per year. Thresholds fixed here, not tuned.
Output: data/regime_model/money_test.json (archived, never overwritten).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
from regime_calibrate_cycle import ensemble_inputs  # noqa: E402
from regime_model import answer_keys as ak  # noqa: E402
from regime_model.pit_data import PointInTimeStore  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402

M = rc.D / "market"
LATE, REC = ak.PHASES.index("Late-cycle"), ak.PHASES.index("Recession")


def french():
    rows = []
    for line in (M / "F-F_Research_Data_Factors.CSV").read_text().splitlines()[4:]:
        if not line.strip() or not line[:6].isdigit():
            break
        p = [x.strip() for x in line.split(",")]
        rows.append((pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0), float(p[1]) / 100, float(p[4]) / 100))
    return pd.DataFrame(rows, columns=["date", "eq_xs", "rf"]).set_index("date")


def month_end(sid):
    s = pd.read_csv(M / f"{sid}.csv", na_values=".", parse_dates=["date"]).dropna().set_index("date")["value"] / 100
    return s.resample("ME").last()


def par_price(y, coupon, years):
    n = int(round(years * 2)); c = coupon / 2 * 100; r = y / 2
    t = np.arange(1, n + 1)
    return float(np.sum(c / (1 + r) ** t) + 100 / (1 + r) ** n)


def dmod(y, years):
    n = int(years * 2); r = y / 2; t = np.arange(1, n + 1)
    cf = np.full(n, r * 100); cf[-1] += 100
    pv = cf / (1 + r) ** t
    return float(np.sum(t / 2 * pv) / np.sum(pv) / (1 + r))


def returns():
    f = french()
    y10, baa = month_end("DGS10"), month_end("DBAA")
    out = f.copy()
    tsy, crd = {}, {}
    for d in f.index:
        p = d - pd.offsets.MonthEnd(1)
        if p in y10.index and d in y10.index:
            tsy[d] = (par_price(y10[d], y10[p], 10 - 1 / 12) - 100 + 100 * y10[p] / 12) / 100
        if all(x in s.index for x in (p, d) for s in (y10, baa)):
            s0, s1 = baa[p] - y10[p], baa[d] - y10[d]
            crd[d] = s0 / 12 - dmod(baa[p], 20) * (s1 - s0)
    out["tsy_xs"] = pd.Series(tsy) - out["rf"]
    out["credit_xs"] = pd.Series(crd)
    out["tsy_tot"] = pd.Series(tsy)
    return out


def nw_ols(y, X, lags):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b; n = len(y)
    S = (X * e[:, None]).T @ (X * e[:, None]) / n
    for k in range(1, lags + 1):
        G = (X[k:] * e[k:, None]).T @ (X[:-k] * e[:-k, None]) / n
        S += (1 - k / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n); V = Q @ S @ Q / n
    se = np.sqrt(np.diag(V)); t = b / se
    from scipy.stats import norm
    return {"coef": b[1:].tolist(), "se": se[1:].tolist(), "p": (2 * norm.sf(np.abs(t[1:]))).tolist(), "n": n}


def strategy(sig_hi, R, cost=0.001):
    w = np.where(sig_hi, 0.30, 0.60)
    w_prev = np.r_[0.60, w[:-1]]
    eq = R["eq_xs"].to_numpy() + R["rf"].to_numpy(); bd = R["tsy_tot"].to_numpy()
    r = w * eq + (1 - w) * bd - cost * np.abs(w - w_prev) * 2
    xs = r - R["rf"].to_numpy()
    wealth = np.cumprod(1 + r)
    return {"ann return": float(wealth[-1] ** (12 / len(r)) - 1), "ann vol": float(np.std(r) * np.sqrt(12)),
            "sharpe": float(np.mean(xs) / np.std(xs) * np.sqrt(12)),
            "max drawdown": float(np.min(wealth / np.maximum.accumulate(wealth) - 1)),
            "switches per year": float(np.sum(w != w_prev) * 12 / len(r)), "months defensive": int(np.sum(sig_hi))}


def analyse(sig, R):
    R = R.loc[sig.index]
    out = {"months": [str(sig.index[0].date()), str(sig.index[-1].date()), len(sig)]}
    D = sig["D"].to_numpy()
    for a in ("eq_xs", "tsy_xs", "credit_xs"):
        y = R[a].to_numpy(); ok = ~np.isnan(y)
        out[f"{a} on D, 1m"] = nw_ols(y[ok], D[ok], 3)
        out[f"{a} on R, 1m"] = nw_ols(y[ok], sig["R"].to_numpy()[ok], 3)
        out[f"{a} on D and curve, 1m"] = nw_ols(y[ok], np.column_stack([D[ok], sig["C"].to_numpy()[ok]]), 3)
        out[f"{a} on curve, 1m"] = nw_ols(y[ok], sig["C"].to_numpy()[ok], 3)
        y3 = pd.Series(y, index=sig.index).rolling(3).sum().shift(-2).to_numpy(); ok3 = ~np.isnan(y3)
        out[f"{a} on D, 3m"] = nw_ols(y3[ok3], D[ok3], 5)
        b = pd.cut(D, [-1, 0.3, 0.5, 2], labels=["D<0.3", "0.3-0.5", "D>=0.5"])
        out[f"{a} by bucket, annualised"] = {str(k): [float(np.nanmean(y[b == k]) * 12), int(np.sum(b == k))]
                                            for k in ["D<0.3", "0.3-0.5", "D>=0.5"]}
    Rs = R.dropna(subset=["tsy_tot"])
    s = sig.loc[Rs.index]
    out["strategy: model (D >= 0.5 defensive)"] = strategy(s["D"].to_numpy() >= 0.5, Rs)
    out["strategy: curve inverted defensive"] = strategy(s["C"].to_numpy() == 1, Rs)
    out["strategy: static 60/40"] = strategy(np.zeros(len(Rs), bool), Rs)
    return out


def main():
    store = PointInTimeStore()
    sigs = []
    for f in ("eval_cycle_dev_realtime.csv", "holdout_cycle_direct.csv"):
        idx, P, _ = ensemble_inputs(rc.D / f, store)
        sigs.append(pd.DataFrame({"D": P[1][:, LATE] + P[1][:, REC], "R": P[1][:, REC]}, index=idx))
    sig = pd.concat(sigs)
    gs, tb = (ak.to_month_end(store.as_of(s, pd.Timestamp.today())) for s in ("GS10", "TB3MS"))
    sig["C"] = ((gs - tb).reindex(sig.index) < 0).astype(float)
    R = returns()
    R.index = R.index - pd.offsets.MonthEnd(1)          # row d now holds returns of month d + 1
    sig = sig[sig.index.isin(R.dropna(subset=["eq_xs"]).index)]
    res = {"development 1992-2014": analyse(sig.loc[:"2014-12-31"], R),
           "2015-2024": analyse(sig.loc["2015-01-31":], R)}
    a, b = res["development 1992-2014"]["eq_xs on D, 1m"], res["2015-2024"]["eq_xs on D, 1m"]
    res["primary verdict"] = {"dev slope": a["coef"][0], "dev p": a["p"][0], "2015-24 slope": b["coef"][0],
                              "passes": bool(a["coef"][0] < 0 and a["p"][0] < 0.05 and b["coef"][0] < 0)}
    preserve(rc.D / "money_test.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
