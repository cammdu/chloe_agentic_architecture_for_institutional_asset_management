"""Volatility-managed TAA step (taa_inputs/volatility.py): US development run and the one-shot clean test.

    python scripts/taa_vol_backtest.py --dev    US 1973-2014 (development / context; US data were seen before)
    python scripts/taa_vol_backtest.py --test A   pre-1973 US, scored ONCE (marker file)
    python scripts/taa_vol_backtest.py --test B   emerging markets, scored ONCE (marker file)

Written and committed before any result was computed. The development run does not feed back into the rules.

Portfolios: (equity, bonds, T-bills), SAA 60/40/0 and IPS values from taa_inputs/config.json (locked 4 Dec 2026).
Costs: equity 10bp, bonds 5bp, T-bills 0 per unit traded. Decision at month end t, return earned in month t+1.
    development   US equity (French 3-factor files), 10y Treasury par bond from DGS10 month-end, 1973-01..2014-12
    test A        US equity 1931-07..1972-12 (first month with 60 months of volatility history); bonds = Moody's Aaa
                  20-year par bond from the monthly average yield (Treasury yields are not available daily that far back);
                  T-bill = French RF
    test B        emerging-market equity (French Emerging Markets factors, USD, from 1989-07; first decision once 60
                  months of volatility history exist) to the end of the file; bonds = US 10y Treasury par bond from DGS10;
                  T-bill = French RF
Benchmark: the SAA through the same machinery with no tilt (same band, turnover cap and costs).

Statistics (net of costs, excess over T-bills): annualised return, volatility, Sharpe, max drawdown; and the
Moreira-Muir alpha: OLS of TAA excess on SAA excess, intercept alpha, Newey-West (6 lags) standard error.

PRE-REGISTERED PASS RULE: the step passes if ALL hold:
    (1) test A: alpha > 0 with one-sided Newey-West p < 0.05
    (2) test B: alpha > 0
    (3) in both tests, max drawdown of the TAA step no deeper than the SAA's
Writes data/regime_model/taa_vol_dev.json or taa_vol_test.json plus monthly CSVs (archived, never overwritten).
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_compare_cycle as rc  # noqa: E402
import regime_money_test as mt  # noqa: E402
from regime_model.results_archive import preserve  # noqa: E402
from taa_inputs import decision as dc, multi_data as md, volatility as vm  # noqa: E402

M = rc.D / "market"
COSTS = np.array([0.0010, 0.0005, 0.0])


def french_csv(path_or_text, daily=False):
    text = path_or_text if isinstance(path_or_text, str) else Path(path_or_text).read_text(errors="ignore")
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if "Mkt-RF" in l)
    cols = [c.strip() for c in lines[i].split(",")]
    n = 8 if daily else 6
    rows = []
    for l in lines[i + 1:]:
        p = [x.strip() for x in l.split(",")]
        if not p[0].isdigit() or len(p[0]) != n:
            break
        d = pd.Timestamp(p[0]) if daily else pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0)
        rows.append([d] + [float(v) / 100 for v in p[1:len(cols)]])
    T = pd.DataFrame(rows, columns=["date"] + cols[1:]).set_index("date")
    return T


def load(name_part, daily):
    """A French CSV in data/regime_model/market, or inside a zip there, whose name contains name_part."""
    for f in sorted(M.iterdir()):
        if name_part.lower() in f.name.lower():
            if f.suffix.lower() == ".zip":
                z = zipfile.ZipFile(f); return french_csv(z.read(z.namelist()[0]).decode("latin-1"), daily)
            return french_csv(f, daily)
    raise FileNotFoundError(name_part)


def run(eq_xs, rf, bond_tot, daily_xs, start, end, cfg, monthly_vol=False):
    sig = vm.realised_vol_monthly(eq_xs.dropna()) if monthly_vol else vm.realised_vol(daily_xs)
    star = vm.normal_vol(sig)
    A = pd.DataFrame({"equity": eq_xs + rf, "bonds": bond_tot, "tbills": rf}).dropna()
    saa = np.array([cfg["saa_weights"]["value"][k] for k in dc.ASSETS])
    m = cfg["risk_budget"]["max_tilt_per_asset"]["value"]
    win, shrink = cfg["risk_model"]["window_months"], cfg["risk_model"]["shrink_to_diagonal"]
    dates = [d for d in A.loc[start:end].index if np.isfinite(star.get(d, np.nan)) and len(A.loc[:d]) >= win]
    out = {}
    for zero in (False, True):
        w = saa.copy(); rows = []
        for d in dates:
            nxt = d + pd.offsets.MonthEnd(1)
            if nxt not in A.index:
                break
            a = 0.0 if zero else vm.equity_tilt(sig[d], star[d], saa[0], m)
            Sigma = dc.risk_model(A.loc[:d].iloc[-win:].to_numpy(), shrink)
            o = vm.decide(w, saa, a, Sigma, cfg, COSTS)
            wn = o["new_holdings"]; r = A.loc[nxt].to_numpy()
            ret = float(wn @ r - o["cost"])
            rows.append({"date": d, "xs": ret - A.at[nxt, "tbills"], "w_equity": wn[0], "w_tbills": wn[2],
                         "sigma": sig[d], "sigma_star": star[d], "traded": float(np.abs(o["trade"]).sum() / 2),
                         "cost": o["cost"], "reasons": "; ".join(o["reasons"])})
            g = wn * (1 + r); w = g / g.sum()
        out["SAA" if zero else "TAA"] = pd.DataFrame(rows).set_index("date")
    T, B = out["TAA"], out["SAA"]

    def st(x):
        w_ = np.cumprod(1 + x)
        return {"ann excess return": float(x.mean() * 12), "ann vol": float(x.std() * np.sqrt(12)),
                "sharpe": float(x.mean() / x.std() * np.sqrt(12)), "max drawdown": float(np.min(w_ / np.maximum.accumulate(w_) - 1))}

    Xc = np.column_stack([np.ones(len(B)), B["xs"].to_numpy()])
    b = np.linalg.lstsq(Xc, T["xs"].to_numpy(), rcond=None)[0]
    e = T["xs"].to_numpy() - Xc @ b; n = len(e)
    S = (Xc * e[:, None]).T @ (Xc * e[:, None]) / n
    for k in range(1, 7):
        G = (Xc[k:] * e[k:, None]).T @ (Xc[:-k] * e[:-k, None]) / n; S += (1 - k / 7) * (G + G.T)
    Q = np.linalg.inv(Xc.T @ Xc / n); se_a = float(np.sqrt((Q @ S @ Q / n)[0, 0]))
    from scipy.stats import norm
    res = {"window": [str(T.index[0].date()), str(T.index[-1].date()), len(T)],
           "TAA": {**st(T["xs"].to_numpy()), "months de-risked": int((T["w_equity"] < saa[0] - 0.005).sum()),
                   "turnover per year": float(T["traded"].mean() * 12), "cost per year": float(T["cost"].mean() * 12)},
           "SAA (same band and costs)": st(B["xs"].to_numpy()),
           "alpha": {"per year": float(b[0] * 12), "beta": float(b[1]), "NW t": float(b[0] / se_a),
                     "one-sided p": float(norm.sf(b[0] / se_a))}}
    return res, T.join(B[["xs"]].rename(columns={"xs": "saa_xs"}))


def us_data():
    f = mt.french(); R = mt.returns()
    daily = load("F-F_Research_Data_Factors_daily", True)
    return f, R, daily


def main():
    cfg = dc.load_config()
    f, R, daily = us_data()
    if "--test" in sys.argv:
        # Parts A and B are scored separately (each once, own marker) because the emerging-markets daily file arrived
        # later; the rules are fixed, so the order cannot change anything. The joint pass rule is applied once both exist.
        part = sys.argv[sys.argv.index("--test") + 1]
        mk = rc.D / f"TAA_VOL_TEST_{part}_SCORED"
        assert part in ("A", "B") and not mk.exists(), f"test {part} was already scored"
        if part == "A":
            aaa = md.bond_return(md.fred("AAA", "mean"), 20)
            res, T = run(f["eq_xs"], f["rf"], aaa, daily["Mkt-RF"], "1926-07-31", "1972-12-31", cfg)
            name = "taa_vol_test_A_us_pre1973"
        else:
            # French publishes no daily EM file, so part B uses the monthly volatility estimate
            # (volatility.realised_vol_monthly), fixed before running. Everything else is unchanged.
            em = load("Emerging_5_Factors_CSV", False)
            em = em[em["Mkt-RF"] > -99]
            res, T = run(em["Mkt-RF"], em["RF"], R["tsy_tot"], None, "1989-07-31", "2030-12-31", cfg, monthly_vol=True)
            res["note"] = "volatility estimated from the last 6 MONTHLY returns (no daily EM data exist), unlike the daily US version"
            name = "taa_vol_test_B_em"
        preserve(rc.D / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        T.to_csv(preserve(rc.D / f"{name}_months.csv"))
        mk.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
        pa, pb = rc.D / "taa_vol_test_A_us_pre1973.json", rc.D / "taa_vol_test_B_em.json"
        if pa.exists() and pb.exists():
            rA, rB = json.loads(pa.read_text()), json.loads(pb.read_text())
            fin = {"pass rule": "A: alpha > 0, one-sided NW p < 0.05; B: alpha > 0; both: drawdown no deeper than SAA",
                   "pass": bool(rA["alpha"]["per year"] > 0 and rA["alpha"]["one-sided p"] < 0.05 and rB["alpha"]["per year"] > 0
                                and all(r["TAA"]["max drawdown"] >= r["SAA (same band and costs)"]["max drawdown"] for r in (rA, rB)))}
            preserve(rc.D / "taa_vol_test_verdict.json").write_text(json.dumps(fin, indent=1))
            res = {"this part": res, "verdict": fin}
    else:
        res, T = run(f["eq_xs"], f["rf"], R["tsy_tot"], daily["Mkt-RF"], "1973-01-31", "2014-12-31", cfg)
        res = {"US 1973-2014 (development, not a clean test)": res}
        preserve(rc.D / "taa_vol_dev.json").write_text(json.dumps(res, indent=1, default=float))
        T.to_csv(preserve(rc.D / "taa_vol_dev_months.csv"))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
