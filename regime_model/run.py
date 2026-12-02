"""One monthly run of the regime model: fit (or load) parameters, filter, write auditable outputs.

Outputs in out_dir:
  macro-view.json     Ang's macro agent artifact, via agent_tools.write_macro_view_json:
                        regime      = argmax_j P_cycle(j) at h = 0   (P_cycle from cycle_direct.forecast)
                        confidence  = that probability (a calibrated posterior, not a softmax of points)
                        scores      = s_g, s_pi, s_pol, s_fc in [-3, 3]:
                          s_g   = clip( mean(f_{T-2..T}) / sd(f history) )        latent activity factor
                          s_pi  = clip( (pi_T - 2) / sd(pi history) )            core PCE 12-month rate vs 2%
                          s_pol = clip( (r_T - mean(r)) / sd(r) ),  r = fed funds - pi   real policy rate
                          s_fc  = clip( NFCI_T )                                  already a z-score; + = tighter
                        rationale   = a fixed template filled with the numbers below (no LLM)
  regime-model.json   phases, inflation and 8 cells at h = 0, 1, 3; cells ruled out; the conformal set
                      (alpha = 10%, a_t from the last ACI state, or 0.10 if none); data as-of dates; seed
  regime-run-manifest.json   everything needed to reproduce the run: as-of date, seed, draws, refit date,
                      last observation of every input, git commit, package versions

Every quantity is deterministic given the as-of date, the cached data and the seed.
"""
from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from . import answer_keys as ak
from . import cycle_direct as cd
from . import cycle_factor as cf
from . import inflation_switches as isw
from . import inputs
from .catalog import CATALOG
from .inflation_filter import (TrendParams, filter_inflation_trend, first_print_yoy, fit_local_trend,
                               monthly_annualised, revision_variance_of_yoy)
from .joint import ALPHA, CELLS, conformal_set, joint_probs, ruled_out
from .pit_data import PointInTimeStore

SEED = 20261202
HORIZONS = (0, 1, 3)
G7 = ("CA", "GB", "DE", "FR", "IT", "JP")


def _clip(v: float) -> float:
    return float(np.clip(v, -3.0, 3.0))


def fit_all(store: PointInTimeStore, refit_date: pd.Timestamp, seed: int = SEED) -> Dict[str, Any]:
    """All parameter posteriors using only data and labels known on refit_date."""
    today = pd.Timestamp.today().normalize()
    cutoff = refit_date - pd.DateOffset(months=ak.LABEL_LAG_MONTHS)
    us_final = ak.yoy(store.as_of("PCEPILFE", today))
    pis = {"US": us_final[us_final.index <= cutoff]}
    for c in G7:
        s = ak.to_month_end(store.as_of(f"CPGRLE01{c}M659N", today))
        pis[c] = s[s.index <= cutoff]
    up = isw.fit_switch_model(isw.switch_rows(pis, "up"), "up", seed=seed, n_iter=8000, burn=2000, thin=10)
    dn = isw.fit_switch_model(isw.switch_rows(pis, "down"), "down", seed=seed, n_iter=8000, burn=2000, thin=10)
    # inflation filter version 2: local linear trend on monthly annualised core PCE (inflation_filter.py)
    s2_rev = revision_variance_of_yoy(first_print_yoy(store.history("PCEPILFE"), monthly_annualised),
                                      monthly_annualised(store.as_of("PCEPILFE", today)))
    ym = monthly_annualised(store.as_of("PCEPILFE", refit_date))
    lt = fit_local_trend(ym[(ym.index < refit_date) & (ym.index >= "1960-01-31")], seed=seed, extra_obs_var=s2_rev)
    infl = TrendParams.from_posteriors(lt, up, dn, n_draws=200, s2_rev=s2_rev)
    fp = cf.fit_factor(inputs.factor_growth(store, refit_date), seed=seed)
    e, _ = inputs.cycle_evidence(store, refit_date, fp)
    key = ak.cycle_key(*[store.as_of(s, today) for s in ("GDPC1", "GDPPOT", "USREC", "USARECM")])["phase"]
    cp = cd.fit_direct(cd.feature_frame(e, inputs.drivers(store, refit_date)), key[key.index <= cutoff], seed=seed)
    return {"refit_date": str(refit_date.date()), "seed": seed, "inflation": infl, "factor": fp, "cycle": cp,
            "switch_summary": pd.concat([up.summary(), dn.summary()]).to_dict("records")}


def load_or_fit(store: PointInTimeStore, as_of: pd.Timestamp, cache_dir: Path, seed: int = SEED) -> Dict[str, Any]:
    """Parameters are refitted once a year, as of 31 December of the previous year."""
    refit = pd.Timestamp(year=as_of.year, month=1, day=1) - pd.Timedelta(days=1)
    path = cache_dir / f"params_v3_{refit.date()}_seed{seed}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    p = fit_all(store, refit, seed)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(p))
    return p


def run(as_of: str | pd.Timestamp, out_dir: str | Path = "data/regime_model/latest", seed: int = SEED,
        store: PointInTimeStore | None = None) -> Dict[str, Any]:
    d = pd.Timestamp(as_of).normalize()
    month = d + pd.offsets.MonthEnd(0)
    store = store or PointInTimeStore()
    out = Path(out_dir)
    params = load_or_fit(store, d, Path("data/regime_model/params"), seed)

    # inflation
    x = ak.yoy(store.as_of("PCEPILFE", d))
    x = x[x.index < month]
    ym = monthly_annualised(store.as_of("PCEPILFE", d))
    infl = filter_inflation_trend(ym[(ym.index < month) & (ym.index >= "1960-01-31")], params["inflation"], month,
                                  HORIZONS)
    p_high = infl["high"]
    # cycle
    e, _ = inputs.cycle_evidence(store, d, params["factor"])
    drv = inputs.drivers(store, d)
    p_cyc = cd.forecast(cd.feature_frame(e, drv), params["cycle"], month, HORIZONS)
    # cells
    cells = {h: joint_probs(p_cyc[h], p_high[h]) for h in HORIZONS}
    conf_set = [CELLS[i] for i in conformal_set(cells[0], ALPHA)]

    # Ang's dimension scores
    f = e["f"]
    s_g = _clip(f.iloc[-3:].mean() / f.std())
    s_pi = _clip((x.iloc[-1] - 2.0) / x.std())
    ff = ak.to_month_end(store.as_of("FEDFUNDS", d))
    real = (ff - x.reindex(ff.index)).dropna()
    s_pol = _clip((real.iloc[-1] - real.mean()) / real.std())
    s_fc = _clip(drv["nfci"].iloc[-1])
    j = int(np.argmax(p_cyc[0]))
    regime, confidence = ak.PHASES[j], float(p_cyc[0][j])
    top = sorted(zip(CELLS, cells[0]), key=lambda t: -t[1])[:3]
    rationale = (
        f"Regime model as of {d.date()}: {regime} with probability {confidence:.0%} "
        f"(1 month ahead {p_cyc[1][j]:.0%}, 3 months {p_cyc[3][j]:.0%}). "
        f"P(inflation High, underlying core PCE above 2%) = {p_high[0]:.0%}; "
        f"underlying {infl['level']:.1f}% (sd {infl['level_sd']:.1f}), P(rising) = {infl['rising']:.0%}. "
        f"Most likely cells: " + "; ".join(f"{a}/{b} {v:.0%}" for (a, b), v in top) + ". "
        f"Ruled out (<5%): {len(ruled_out(cells[0]))} of 8 cells. "
        f"Scores: growth {s_g:+.2f}, inflation {s_pi:+.2f}, policy {s_pol:+.2f}, financial conditions {s_fc:+.2f}."
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent_tools import write_macro_view_json
    write_macro_view_json(regime, {"s_g": s_g, "s_pi": s_pi, "s_pol": s_pol, "s_fc": s_fc}, confidence,
                          rationale, out, as_of_date=str(d.date()))

    result = {
        "as_of_date": str(d.date()),
        "phases": {f"h{h}": dict(zip(ak.PHASES, map(float, p_cyc[h]))) for h in HORIZONS},
        "inflation_high": {f"h{h}": float(p_high[h]) for h in HORIZONS},
        "inflation_underlying": {"level_pct": infl["level"], "level_sd": infl["level_sd"],
                                 "trend_pp_per_month": infl["trend"], "p_rising": infl["rising"]},
        "cells": {f"h{h}": {f"{a}|{b}": float(v) for (a, b), v in zip(CELLS, cells[h])} for h in HORIZONS},
        "ruled_out_h0": [f"{a}|{b}" for a, b in ruled_out(cells[0])],
        "conformal_set_90_h0": [f"{a}|{b}" for a, b in conf_set],
        "scores": {"s_g": s_g, "s_pi": s_pi, "s_pol": s_pol, "s_fc": s_fc},
    }
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except OSError:
        sha = "unknown"
    manifest = {
        "as_of_date": str(d.date()), "seed": seed, "refit_date": params["refit_date"], "git_commit": sha,
        "posterior_draws": {"inflation": int(params["inflation"].q_mu.size), "cycle": int(params["cycle"].draws[0].shape[0])},
        "last_observation": {s.fred_id: str(store.as_of(s.fred_id, d).index.max().date())
                             for s in CATALOG if not store.as_of(s.fred_id, d).empty},
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "regime-model.json").write_text(json.dumps(result, indent=2))
    (out / "regime-run-manifest.json").write_text(json.dumps(manifest, indent=2))
    return result


def taa_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Format a run history for agent_tactical_allocation.regime_inputs_from_frame (PR #11).
    The probabilities are already point-in-time at the decision date, so pass publication_lag_months=0.
    Uses the 1-month-ahead phase probabilities (the TAA holding month)."""
    cols = {f"p_{p}": history[f"p_{p}_h1"] for p in ak.PHASES}
    f = pd.DataFrame(cols, index=history.index)
    f["regime"] = f.idxmax(axis=1).str[2:]
    return f
