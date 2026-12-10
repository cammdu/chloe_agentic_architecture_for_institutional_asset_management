"""Currency carry + time-series momentum: the one-shot test (taa_inputs/fx.py, config_fx.json). Pre-registered 8 Dec 2026.

    python scripts/taa_fx_backtest.py --download   fetch the FRED series in config_fx.json (free, no API key)
    python scripts/taa_fx_backtest.py --test       score ONCE (marker file); refuses to run a second time

Written and committed before any exchange-rate data was downloaded or looked at in this project.

PRE-REGISTERED PASS RULE: the combined strategy (0.5 carry + 0.5 momentum, net of costs) passes if BOTH
    (1) mean monthly net return > 0 with one-sided Newey-West (6 lags) p < 0.05 over the whole window
    (2) mean net return > 0 over the 2000-01 onward part of the window (the later, harder period for carry)
Reported, not decisive: carry alone, momentum alone, subperiods (before 2000, 2000-2014, 2015 on), Sharpe, max drawdown,
correlation with US equity excess returns (French Mkt-RF), mean return in months when US equities fell more than 5%,
and mean return in months when the trend overlay would be de-risked (US equity 12-month excess return < 0). The last
two say whether this sleeve would help or hurt the overlay's insurance role.

What the result decides: pass -> FX carry/momentum becomes a candidate TAA sleeve, sized inside the IPS tracking-error
budget in a later, separate step. Fail -> FX carry and momentum are dropped and not re-tested on this data.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from taa_inputs import fx, multi_data as md  # noqa: E402

OUT = fx.ROOT / "data" / "regime_model"
MARKER = OUT / "TAA_FX_SCORED"
NW_LAGS = 6


def series_ids(cfg):
    ids = {cfg["usd_rate"]}
    for d in cfg["currencies"].values():
        ids |= {d["spot"], d["rate"]}
        ids |= {d["rate_fallback"]} if "rate_fallback" in d else set()
    return sorted(ids)


def download(cfg, force=False):
    for sid in series_ids(cfg):
        p = fx.M / f"{sid}.csv"
        if p.exists() and not force:
            continue
        try:
            raw = urllib.request.urlopen(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=60).read().decode()
        except urllib.error.HTTPError as e:
            print(sid, "NOT AVAILABLE:", e.code); continue
        lines = raw.strip().splitlines()
        p.write_text("date,value\n" + "\n".join(lines[1:]) + "\n")
        print(sid, len(lines) - 1, "rows")


def nw_mean(r):
    r = np.asarray(r); n = len(r); e = r - r.mean()
    s = e @ e / n
    for k in range(1, NW_LAGS + 1):
        s += 2 * (1 - k / (NW_LAGS + 1)) * (e[k:] @ e[:-k]) / n
    t = r.mean() / np.sqrt(s / n)
    return float(t), float(norm.sf(t))


def stats(r):
    w = np.cumprod(1 + r.to_numpy()); t, p = nw_mean(r)
    return {"window": [str(r.index[0].date()), str(r.index[-1].date()), len(r)],
            "ann mean": float(r.mean() * 12), "ann vol": float(r.std() * np.sqrt(12)),
            "sharpe": float(r.mean() / r.std() * np.sqrt(12)),
            "max drawdown": float(np.min(w / np.maximum.accumulate(w) - 1)), "NW t": t, "one-sided p": p}


def report(B, mkt):
    r = B["ret"]; m = mkt.reindex(r.index)
    trend_off = np.log1p(mkt).rolling(12, min_periods=12).sum().shift(1).reindex(r.index) < 0
    return {**stats(r), "cost per year": float(B["cost"].mean() * 12), "mean gross leverage": float(B["gross_leverage"].mean()),
            "corr with US equity": float(r.corr(m)),
            "mean when US equity < -5% (per month)": float(r[m < -0.05].mean()), "months US equity < -5%": int((m < -0.05).sum()),
            "mean when trend overlay de-risked (per month)": float(r[trend_off].mean()), "months de-risked": int(trend_off.sum())}


def main():
    cfg = fx.load_config()
    if "--download" in sys.argv:
        download(cfg); return
    if "--test" not in sys.argv:
        sys.exit(__doc__)
    assert not MARKER.exists(), "the FX test was already scored"
    S, R, r_us = fx.load(cfg)
    x = fx.excess_returns(S, R, r_us)
    carry, mom = fx.signals(x, R, r_us, cfg["momentum_months"])
    mkt = md.french_factors()["mkt_xs"]
    runs = {k: fx.backtest(x, carry, mom, cfg, s) for k, s in
            {"combined": ("carry", "momentum"), "carry only": ("carry",), "momentum only": ("momentum",)}.items()}
    res = {k: report(B, mkt) for k, B in runs.items()}
    C = runs["combined"]
    res["subperiods (combined)"] = {lab: stats(C["ret"].loc[a:b]) for lab, (a, b) in
                                    {"before 2000": ("1900", "1999-12-31"), "2000-2014": ("2000", "2014-12-31"), "2015 on": ("2015", "2030")}.items()
                                    if len(C.loc[a:b]) > 24}
    late = C["ret"].loc["2000":]
    res["pass rule"] = "combined net mean > 0 with one-sided NW(6) p < 0.05 over the window AND net mean > 0 from 2000-01 on"
    res["pass"] = bool(res["combined"]["ann mean"] > 0 and res["combined"]["one-sided p"] < 0.05 and late.mean() > 0)
    (OUT / "taa_fx_test.json").write_text(json.dumps(res, indent=1))
    C.join(runs["carry only"][["ret"]].rename(columns={"ret": "ret_carry"})).join(
        runs["momentum only"][["ret"]].rename(columns={"ret": "ret_mom"})).to_csv(OUT / "taa_fx_test_months.csv")
    MARKER.write_text(f"scored {pd.Timestamp.now().isoformat()}\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
