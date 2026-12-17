"""Rule-out model (agent_regime_elimination.py: published labels + recession vote) on data as published at each date,
current and macro-only (no NFCI, Baa spread or yield curve; Chloe, 17 Dec 2026).

For each month-end t from 1967 the raw series are read as known on t (ALFRED vintages; before a series' first vintage,
its earliest vintage released after the measured median lag, i.e. pseudo real time), the indicator panel, confirmed
levels and recession vote are rebuilt from that snapshot and row t is kept. The model is then fitted and filtered
walk-forward on these real-time rows from Jan 1980 (labels lagged 24 months), with revision-noise widening.
The revised-data run uses today's data for every row. Keyless: reads cached revision histories only.

Inputs:  data/regime_model/pit/<id>.parquet (catalog series) and data/regime_model/pit_extra/<id>.parquet for
         SAHMREALTIME, CFNAIMA3, GACDFSA066MSFRBPHI, TCU, RECPROUSM156N (ALFRED downloads of 11 Dec 2026).
Output:  data/regime_model/rule_out_realtime.csv, four-phase probabilities (Slowdown merged into Late-cycle), columns
         <variant>_<data>/<phase> for variant in {current, macro_only} and data in {realtime, revised}.
Usage:   python scripts/regime_rule_out_realtime.py [END, default 2026-11-30]
The current/realtime columns reproduce analysis/regime_comparison/realtime_rerun (rule_out_as_published) to 4 dp.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import agent_regime_elimination as ae  # noqa: E402
from regime_model import catalog as C, pit_data as P  # noqa: E402

PIT, EXTRA = ROOT / "data/regime_model/pit", ROOT / "data/regime_model/pit_extra"
EXTRA_LAGS = {"SAHMREALTIME": 5, "CFNAIMA3": 23, "GACDFSA066MSFRBPHI": -12, "TCU": 16, "RECPROUSM156N": 34}  # median lag, days
CATALOG_IDS = ["UNRATE", "PAYEMS", "ICSA", "PCEPILFE", "NROU", "NFCI", "BAA", "GS10", "TB3MS", "USREC", "USARECM", "GDPC1", "GDPPOT"]
KEY_IDS = ("USREC", "USARECM", "GDPC1", "GDPPOT")
TODAY = pd.Timestamp("2026-12-01")


def histories():
    H = {}
    for sid, lag in EXTRA_LAGS.items():
        t = pd.read_parquet(EXTRA / f"{sid}.parquet")
        v = t[t.vintage].copy()          # rebuild the pseudo real-time part with the measured median lag
        spec = C.SeriesSpec(sid, "x", "M", True, lag, sid)
        tb = P.build_revision_table(v[["date", "value", "realtime_start", "realtime_end"]].assign(
            realtime_end=lambda d: d.realtime_end.where(d.realtime_end < P.FAR_FUTURE, None).astype("datetime64[ns]")
            .dt.strftime("%Y-%m-%d").fillna(P.REALTIME_MAX)), spec)
        H[sid] = P.RevisionHistory(spec, tb)
    for sid in CATALOG_IDS:
        H[sid] = P.RevisionHistory(C.BY_ID[sid], pd.read_parquet(PIT / f"{sid}.parquet"))
    return H


def realtime_panel(H, end):
    rows, t0 = [], time.time()
    p = ae.RegimeEliminationParams()
    for k, t in enumerate(pd.date_range("1967-01-31", end, freq="ME")):
        raw_t = {sid: h.as_of(t) for sid, h in H.items() if sid not in KEY_IDS}
        conf_t, _ = ae.confirmed_panel(ae.point_in_time(ae.build_indicator_panel(raw_t)), p.change_min_history)
        r = conf_t.reindex([t]).iloc[0].copy()
        nf = na = 0
        for sid, op, thr, lag in ae.RECESSION_VOTE_RULES:   # same rule as recession_vote_count, read at row t
            x = ae._monthly(raw_t[sid]).get(t - pd.offsets.MonthEnd(lag), np.nan)
            if pd.notna(x):
                na += 1; nf += int(x <= thr if op == "<=" else x >= thr)
        r[ae.RECESSION_VOTE_COLUMN] = float(nf) if na >= p.vote_min_available else np.nan
        r.name = t; rows.append(r)
        if k % 120 == 0:
            print(t.date(), f"{time.time() - t0:.0f}s", flush=True)
    RT = pd.DataFrame(rows); RT.index.name = "date"
    return RT


def main(end: str) -> None:
    H = histories()
    latest = {sid: h.as_of(TODAY) for sid, h in H.items()}
    first = {sid: H[sid].first_release() for sid in ["PAYEMS", "UNRATE", "ICSA", "PCEPILFE"]}
    for s in first.values():
        s.index = pd.to_datetime(s.index)
    revised_ids = sorted({s for i in ae.INDICATORS if i.revised for s in i.sources} - {"NROU"})
    noise = ae.estimate_revision_noise(latest, {k: first[k] for k in revised_ids if k in first})
    p = ae.RegimeEliminationParams(label_source="nber_oecd", use_recession_vote=True, vote_uniform_mix=0.0)
    p.revision_noise = noise
    labels = ae.build_regime_labels_published(latest["USREC"], latest["USARECM"], latest["GDPC1"], latest["GDPPOT"],
                                              p.label_min_duration_months)
    conf_l, _ = ae.confirmed_panel(ae.point_in_time(ae.build_indicator_panel(latest)), p.change_min_history)
    conf_l = conf_l.join(ae.recession_vote_count(latest, p.vote_min_available), how="left")
    RT = realtime_panel(H, end)
    out = {}
    for variant, exclude in (("current", ()), ("macro_only", ae.MARKET_INDICATORS)):
        with ae.indicator_set(exclude):
            for name, panel in (("realtime", RT), ("revised", conf_l.loc[:end])):
                probs, _ = ae.run_filter(panel, labels, p, start="1980-01-31", model_panel=panel)
                probs["Late-cycle"] += probs.pop("Slowdown")
                out[f"{variant}_{name}"] = probs[["Expansion", "Late-cycle", "Recession", "Recovery"]]
                print(variant, name, "done", flush=True)
    dst = ROOT / "data/regime_model/rule_out_realtime.csv"
    pd.concat(out, axis=1).to_csv(dst)
    print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-11-30")
