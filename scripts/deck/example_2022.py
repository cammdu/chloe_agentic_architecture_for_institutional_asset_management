"""Worked example for the deck: the same stage-7 decision taken on 1 December 2022 (data through 30 Nov 2022),
then scored over the next 1, 3, 6 and 12 months. The date mirrors the live 1 December 2026 decision, four years
earlier, and was fixed before any outcome was looked at.

Each position is held unchanged from the decision for h months (no rebalancing), so the score is simply
"did leaning the way the readings said help, compared with not leaning":
    trend overlay   active weights (target - strategic) x cumulative asset returns, in % of the portfolio
    signal tilts    (exposure - 1) x cumulative pair return (A - B), per 100 of the trade's usual position
    currency sleeve weights x cumulative currency excess returns, per 100 of sleeve notional
Uses only cached data; no API key.

    python scripts/deck/example_2022.py              ->  data/regime_model/example_2022.json
    python scripts/deck/example_2022.py 2023-01-31   ->  data/regime_model/example_202301.json (decision 1 Feb 2023)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
_ARGS = sys.argv[1:]
sys.argv = ["x"]
import macro_cross_study as m  # noqa: E402
import regime_money_test as mt  # noqa: E402
import live_track as lt  # noqa: E402
from taa_inputs import fx  # noqa: E402

D = pd.Timestamp(_ARGS[0] if _ARGS else "2022-11-30")  # last month end of data; decision the next day
HS = (1, 3, 6, 12)
months = lambda h: pd.date_range(D + pd.offsets.MonthEnd(1), periods=h, freq="ME")
cum = lambda r, h: float(np.prod(1 + r.reindex(months(h)).to_numpy()) - 1)

# ---------------------------------------------------------------- trend overlay (taa_v2, US 60/40)
R = mt.returns()
A = pd.DataFrame({"equity": R["eq_xs"] + R["rf"], "treasury_10y": R["tsy_tot"], "tbills": R["rf"]}).dropna()
v2 = lt.taa_v2(D, A.loc[:D])  # truncated so the decision at D is the "live" last one
act = np.array(v2["target"]) - np.array(v2["saa"] + [0.0])[:3]
overlay = {h: float(sum(act[i] * cum(A[c], h) for i, c in enumerate(A.columns))) for h in HS}
per_asset = {c: {h: cum(A[c], h) for h in HS} for c in A.columns}

# ---------------------------------------------------------------- the three signal tilts (as current_exposure.py)
RA = m.assets(); V = m.variables(); idx = pd.date_range(m.T0, D, freq="ME")
picks = [("infl_dir", "cash", "us_eq", 6), ("p_rec", "ust2", "baa", 12), ("dvix", "aaa", "baa", 3)]
sig = []
for v, a, b, h in picks:
    y = m.fwd(RA[a], RA[b], h, 0).reindex(idx).to_numpy(); x = V[v].reindex(idx).to_numpy()
    f, mu, beta, _ = m.walk_forward(x, y, h, 0)
    s0 = np.sign(mu); dd = pd.Series(f - mu, index=idx); sd = dd.rolling(60, min_periods=24).std().shift(1)
    tilt = np.clip(1 + 0.5 * (dd / sd).to_numpy() * s0, 0, 2)
    expo = float(np.nanmean(tilt[-h:]))
    long_, short_ = (a, b) if s0[-1] > 0 else (b, a)
    hist = V[v].loc[:D].dropna()
    pair = RA[long_].reindex(RA.index), RA[short_].reindex(RA.index)
    pr = {hh: cum(pair[0], hh) - cum(pair[1], hh) for hh in HS}
    sig.append(dict(var=v, long=long_, short=short_, h=h, reading=float(hist.iloc[-1]),
                    pct_rank=float((hist <= hist.iloc[-1]).mean()), exposure=round(expo, 2),
                    pair_return=pr, gain_per_100=({hh: (expo - 1) * pr[hh] for hh in HS})))

# ---------------------------------------------------------------- currency sleeve
cfg = fx.load_config(); S, Rr, r_us = fx.load(cfg)
xr = fx.excess_returns(S, Rr, r_us)
carry, mom = fx.signals(xr, Rr, r_us, cfg["momentum_months"])
w, inv = fx.weights_at(xr, carry, mom, cfg, D)
fxr = {h: float(sum(w[c] * cum(xr[c], h) for c in w.index if w[c] != 0)) for h in HS}

out = dict(decision_date=str((D + pd.Timedelta(days=1)).date()), data_through=str(D.date()), horizons=list(HS),
           overlay=dict(scale=v2.get("scale"), saa=v2["saa"], target=v2["target"], reasons=v2.get("reasons"),
                        gain=overlay, asset_returns=per_asset),
           signals=sig, fx=dict(weights={k: round(float(x), 3) for k, x in w.items() if x != 0}, ret=fxr))
(ROOT / f"data/regime_model/example_{D:%Y%m}.json" if _ARGS else ROOT / "data/regime_model/example_2022.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
