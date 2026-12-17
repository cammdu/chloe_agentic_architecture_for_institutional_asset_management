# =============================================================================
# SELF-DRIVING PORTFOLIO: REGIME ELIMINATION MODEL
# =============================================================================
# Instead of proving which macro regime we are in, rule out the regimes the
# data says it cannot be, and keep a probability on each survivor so the
# portfolio can hedge across them.
#
#   Regimes      Expansion, Late-cycle, Slowdown, Recession, Recovery.
#   Labels       Hindsight answer key from published dating: NBER recession
#                months; otherwise OECD growth-cycle peaks and troughs give the
#                direction (downturn vs upswing) and the CBO output gap gives the
#                level (above or below potential). OECD stopped publishing in
#                Sep 2022; later months use the output-gap direction instead.
#   Evidence     12 free FRED indicators in 6 families, plus the recession vote
#                (CFNAI-MA3 <= -0.70, real-time Sahm >= 0.50pp, Chauvet-Piger
#                >= 50%, each read with its publication lag) as a 7th family
#                with a categorical likelihood per regime. Each indicator has a
#                Student-t likelihood per regime, fitted on labelled history and
#                widened by its revision noise. A reading far outside a regime's
#                range is a soft veto: a likelihood near zero, never exactly 0.
#   Change size  A reading only moves the model in proportion to how big its
#                change is versus the indicator's own past changes (percentile),
#                so 1.99% -> 2.00% across a 2% line changes almost nothing.
#   Filter       Monthly Bayesian forward filter: last month's probabilities pass
#                through a regime transition matrix, then this month's evidence
#                updates them. Families count once each, so correlated labour
#                indicators cannot rule a regime out on their own.
#   Action       tilt strength per regime = (e^(k p) - 1) / (e^k - 1): small
#                when uncertain, growing exponentially with confidence.
#
# All data is free from FRED (no key needed). First-release (vintage) data for
# revision noise needs a free FRED API key in FRED_API_KEY; without it the
# revision noise is taken as zero and the output says so.
# =============================================================================

from __future__ import annotations

import json
import logging
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger: logging.Logger = logging.getLogger(__name__)

REGIMES: Tuple[str, ...] = ("Expansion", "Late-cycle", "Slowdown", "Recession", "Recovery")

FRED_API_OBS_URL: str = "https://api.stlouisfed.org/fred/series/observations"

# Raw FRED series this model reads (id -> what it is, first available year)
RAW_SERIES: Dict[str, str] = {
    "USREC": "NBER recession indicator (1854)",
    "GDPC1": "Real GDP, quarterly (1947)",
    "GDPPOT": "CBO real potential GDP, quarterly (1949)",
    "NROU": "CBO noncyclical rate of unemployment, quarterly (1949)",
    "UNRATE": "Unemployment rate (1948)",
    "PAYEMS": "Nonfarm payrolls (1939)",
    "SAHMREALTIME": "Real-time Sahm rule (1959)",
    "ICSA": "Initial jobless claims, weekly (1967)",
    "CFNAIMA3": "Chicago Fed National Activity Index, 3-month average (1967)",
    "GACDFSA066MSFRBPHI": "Philadelphia Fed manufacturing activity (1968)",
    "TCU": "Capacity utilisation, total industry (1967)",
    "NFCI": "Chicago Fed National Financial Conditions Index, weekly (1971)",
    "BAA": "Moody's Baa corporate yield, monthly (1919)",
    "GS10": "10-year Treasury yield, monthly (1953)",
    "TB3MS": "3-month Treasury bill, monthly (1934)",
    "PCEPILFE": "Core PCE price index (1959)",
    "USARECM": "OECD growth-cycle downturn indicator, month after peak through trough (1947-2022)",
    "RECPROUSM156N": "Chauvet-Piger smoothed recession probability, % (1967)",
}

# Recession vote (the regime guesser's 2-of-3 rule, agent_macro_regime.py): each indicator fires on
# its publisher's threshold, read with its publication lag. The vote count (0-3) is one extra
# evidence family with its own categorical likelihood per regime.
RECESSION_VOTE_RULES: Tuple[Tuple[str, str, float, int], ...] = (
    # (FRED id, direction, threshold, publication lag in months)
    ("CFNAIMA3", "<=", -0.70, 1),
    ("SAHMREALTIME", ">=", 0.50, 1),
    ("RECPROUSM156N", ">=", 50.0, 2),
)
RECESSION_VOTE_COLUMN: str = "recession_votes"
RECESSION_VOTE_FAMILY: str = "recession_vote"


@dataclass(frozen=True)
class Indicator:
    name: str
    family: str
    lag_months: int          # months after the reference month before it is published
    change_window: int       # months over which "how big is this move" is judged
    sources: Tuple[str, ...]  # FRED ids it is built from
    revised: bool            # whether first releases are later revised
    description: str


INDICATORS: Tuple[Indicator, ...] = (
    Indicator("sahm_realtime", "labour", 1, 3, ("SAHMREALTIME",), False, "Real-time Sahm rule, pp"),
    Indicator("unrate_12m_change", "labour", 1, 3, ("UNRATE",), True, "Unemployment rate 12-month change, pp"),
    Indicator("payrolls_3m_ann", "labour", 1, 3, ("PAYEMS",), True, "Payrolls 3-month annualised growth, %"),
    Indicator("claims_yoy", "labour", 0, 3, ("ICSA",), True, "Initial claims 4-week average, year-on-year %"),
    Indicator("cfnai_ma3", "activity", 1, 3, ("CFNAIMA3",), True, "CFNAI 3-month average"),
    Indicator("philly_activity", "activity", 0, 3, ("GACDFSA066MSFRBPHI",), True, "Philadelphia Fed activity index"),
    Indicator("capacity_util", "activity", 1, 3, ("TCU",), True, "Capacity utilisation, %"),
    Indicator("unemployment_gap", "slack", 1, 3, ("UNRATE", "NROU"), True, "Unemployment rate minus CBO natural rate, pp"),
    Indicator("nfci", "financial", 0, 3, ("NFCI",), False, "Chicago Fed financial conditions (monthly mean)"),
    Indicator("baa_spread", "financial", 0, 3, ("BAA", "GS10"), False, "Baa yield minus 10-year Treasury, pp"),
    Indicator("curve_10y3m", "curve", 0, 3, ("GS10", "TB3MS"), False, "10-year minus 3-month Treasury, pp"),
    Indicator("core_pce_yoy", "inflation", 1, 12, ("PCEPILFE",), True, "Core PCE inflation, year-on-year %"),
)
INDICATOR_BY_NAME: Dict[str, Indicator] = {i.name: i for i in INDICATORS}

# Market-priced indicators (financial conditions, credit spread, yield curve). The macro-only variant leaves them out
# so that regime probabilities used to study market signals are not built from those same prices (Chloe, 17 Dec 2026).
MARKET_INDICATORS: Tuple[str, ...] = ("nfci", "baa_spread", "curve_10y3m")


@contextmanager
def indicator_set(exclude: Sequence[str] = ()):
    """Run the model on INDICATORS minus `exclude`, e.g. `with indicator_set(MARKET_INDICATORS): ...`.
    The module functions read INDICATORS at call time, so the swap covers panel building, fitting and filtering;
    the full set is restored on exit. Columns of excluded indicators already in a panel are ignored."""
    global INDICATORS, INDICATOR_BY_NAME
    full, by_name = INDICATORS, INDICATOR_BY_NAME
    unknown = set(exclude) - set(by_name)
    if unknown:
        raise ValueError(f"unknown indicators: {sorted(unknown)}")
    INDICATORS = tuple(i for i in full if i.name not in set(exclude))
    INDICATOR_BY_NAME = {i.name: i for i in INDICATORS}
    try:
        yield INDICATORS
    finally:
        INDICATORS, INDICATOR_BY_NAME = full, by_name


@dataclass
class RegimeEliminationParams:
    label_min_duration_months: int = 6     # shorter non-recession label runs merge into the previous one
    label_source: str = "nber_oecd"        # "nber_oecd" (published dating) or "output_gap" (gap direction)
    label_lag_months: int = 24             # labels are only known with hindsight: fit on months at least this old
    t_dof: float = 2.0                     # Student-t degrees of freedom (fat tails = softer vetoes)
    shrink_episodes: float = 3.0           # pull each regime's fit toward all months, worth this many episodes
    min_scale_frac: float = 0.05           # scale floor as a share of the all-months scale
    change_min_history: int = 36           # past changes needed before the change-size scale is used
    evidence_temperature: float = 0.25     # damp the summed family evidence (families are still correlated)
    probability_floor: float = 0.002       # no regime ever reaches exactly 0, so any can come back
    rule_out_below: float = 0.05           # a regime with a lower probability is reported as ruled out
    tilt_k: float = 3.0                    # exponential tilt curvature
    transition_prior_count: float = 1.0    # Dirichlet pseudo-count per transition-matrix cell
    revision_noise: Dict[str, float] = field(default_factory=dict)  # per indicator, same units
    use_recession_vote: bool = True        # add the 2-of-3 recession vote as its own evidence family
    vote_prior_count: float = 1.0          # Dirichlet pseudo-count per (regime, vote count) cell
    vote_min_available: int = 2            # vote counted only when at least this many of the 3 are published
    vote_uniform_mix: float = 0.0          # optional blend of each regime's vote distribution with uniform (softer veto)


# =============================================================================
# 1. Data: long monthly history, point in time
# =============================================================================

def _monthly(series: pd.Series, how: str = "last") -> pd.Series:
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index)
    return getattr(s.resample("ME"), how)()


def _quarterly_to_monthly(series: pd.Series) -> pd.Series:
    """FRED dates a quarter by its first day; place the value in the quarter's middle month and interpolate."""
    s = series.dropna().sort_index()
    s.index = pd.to_datetime(s.index) + pd.offsets.MonthEnd(2)
    return s.resample("ME").mean().interpolate(limit_area="inside")


def build_indicator_panel(raw: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Turn raw FRED series into the 12 monthly indicators, indexed by reference month-end (not yet lagged)."""
    out: Dict[str, pd.Series] = {}
    unrate = _monthly(raw["UNRATE"])
    payrolls = _monthly(raw["PAYEMS"])
    claims = raw["ICSA"].dropna().sort_index()
    claims.index = pd.to_datetime(claims.index)
    claims_4w = _monthly(claims.rolling(4).mean())
    core_pce = _monthly(raw["PCEPILFE"])
    nrou = _quarterly_to_monthly(raw["NROU"])
    gs10 = _monthly(raw["GS10"])

    out["sahm_realtime"] = _monthly(raw["SAHMREALTIME"])
    out["unrate_12m_change"] = unrate.diff(12)
    out["payrolls_3m_ann"] = ((payrolls / payrolls.shift(3)) ** 4 - 1) * 100
    out["claims_yoy"] = (claims_4w / claims_4w.shift(12) - 1) * 100
    out["cfnai_ma3"] = _monthly(raw["CFNAIMA3"])
    out["philly_activity"] = _monthly(raw["GACDFSA066MSFRBPHI"])
    out["capacity_util"] = _monthly(raw["TCU"])
    out["unemployment_gap"] = unrate - nrou.reindex(unrate.index)
    out["nfci"] = _monthly(raw["NFCI"], "mean")
    out["baa_spread"] = _monthly(raw["BAA"]) - gs10
    out["curve_10y3m"] = gs10 - _monthly(raw["TB3MS"])
    out["core_pce_yoy"] = (core_pce / core_pce.shift(12) - 1) * 100
    panel = pd.DataFrame(out).sort_index()
    panel.index.name = "date"
    return panel[[i.name for i in INDICATORS]]


def point_in_time(panel: pd.DataFrame) -> pd.DataFrame:
    """Shift each indicator by its publication lag: the row for month t holds what was published by the end of t."""
    pit = pd.DataFrame({i.name: panel[i.name].shift(i.lag_months) for i in INDICATORS if i.name in panel})
    if len(pit.index):
        # extend the index so this month's decision row exists even when only lagged data is out
        last = pit.index.max()
        ext = pd.date_range(last, last + pd.offsets.MonthEnd(max(i.lag_months for i in INDICATORS)), freq="ME")
        full = panel.reindex(panel.index.union(ext))
        pit = pd.DataFrame({i.name: full[i.name].shift(i.lag_months) for i in INDICATORS if i.name in full})
        pit = pit.loc[: pit.dropna(how="all").index.max()]
    pit.index.name = "date"
    return pit


def recession_vote_count(raw: Mapping[str, pd.Series], min_available: int = 2) -> pd.Series:
    """
    Point-in-time count (0-3) of recession rules firing at each month-end, each indicator read with its
    publication lag. NaN where fewer than `min_available` indicators are published.
    """
    fires, avail = [], []
    for sid, op, thr, lag in RECESSION_VOTE_RULES:
        if sid not in raw or raw[sid] is None or not len(raw[sid]):
            continue
        x = _monthly(raw[sid]).shift(lag)
        fires.append(((x <= thr) if op == "<=" else (x >= thr)) & x.notna())
        avail.append(x.notna())
    if not fires:
        return pd.Series(dtype=float, name=RECESSION_VOTE_COLUMN)
    idx = fires[0].index
    for f in fires[1:]:
        idx = idx.union(f.index)
    n_fire = sum(f.reindex(idx, fill_value=False).astype(int) for f in fires)
    n_avail = sum(a.reindex(idx, fill_value=False).astype(int) for a in avail)
    out = n_fire.astype(float).where(n_avail >= min_available)
    out.name = RECESSION_VOTE_COLUMN
    out.index.name = "date"
    return out


def download_raw_series(sources=None) -> Dict[str, pd.Series]:
    """Download every raw series from FRED through the repo's cached downloader (free, no key needed)."""
    if sources is None:
        from agent_market_data import FreeDataSources
        sources = FreeDataSources()
    return {sid: sources.fred(sid) for sid in RAW_SERIES}


# =============================================================================
# 2. Labels (hindsight answer key)
# =============================================================================

def output_gap_monthly(gdp: pd.Series, potential: pd.Series) -> pd.Series:
    """Real GDP / CBO potential - 1, in %, interpolated to month-ends."""
    gap = (_quarterly_to_monthly(gdp) / _quarterly_to_monthly(potential) - 1) * 100
    return gap.dropna()


def _merge_short_runs(labels: pd.Series, min_duration: int, protected: str = "Recession") -> pd.Series:
    """
    Merge non-recession runs shorter than min_duration into a neighbouring non-recession run (the one
    before, else the one after). A short run between two recession months, or with no neighbour, stays.
    Recession months are never relabelled, and nothing is ever relabelled as Recession.
    """
    lab = labels.copy()
    kept: set = set()
    for _ in range(10_000):
        runs = (lab != lab.shift()).cumsum()
        sizes = lab.groupby(runs).transform("size")
        short = (sizes < min_duration) & (lab != protected)
        starts = [s for s in runs[short].unique() if (lab[runs == s].index[0]) not in kept]
        if not starts:
            break
        idx = lab.index[runs == starts[0]]
        pos_before = lab.index.get_loc(idx[0]) - 1
        pos_after = lab.index.get_loc(idx[-1]) + 1
        before = lab.iloc[pos_before] if pos_before >= 0 else None
        after = lab.iloc[pos_after] if pos_after < len(lab) else None
        fill = before if before not in (None, protected) else (after if after not in (None, protected) else None)
        if fill is None:
            kept.add(idx[0])
            continue
        lab.loc[idx] = fill
    return lab


def build_regime_labels_published(usrec: pd.Series, oecd_downturn: pd.Series, gdp: pd.Series, potential: pd.Series,
                                  min_duration: int = 6, start: str = "1960-01-01") -> pd.Series:
    """
    Monthly regime labels from published dating, not from any model:
      Recession   NBER recession month (FRED USREC)
      Late-cycle  OECD growth-cycle downturn (FRED USARECM), not an NBER recession, CBO output gap >= 0
      Slowdown    the same with the output gap < 0
      Expansion   OECD growth-cycle upswing with the output gap >= 0
      Recovery    the same with the output gap < 0
    Direction comes from OECD's published peak and trough dates; only the level split (above or below
    potential) uses the CBO gap. OECD stopped publishing the US chronology in Sep 2022; later months fall
    back to the output-gap direction labels of build_regime_labels.
    """
    gap = output_gap_monthly(gdp, potential)
    rec = _monthly(usrec).reindex(gap.index)
    down_src = _monthly(oecd_downturn)
    down = down_src.reindex(gap.index)
    lab = pd.Series(np.where(down == 1, np.where(gap >= 0, "Late-cycle", "Slowdown"),
                             np.where(gap >= 0, "Expansion", "Recovery")), index=gap.index, dtype=object)
    lab[down.isna()] = None
    lab[rec == 1] = "Recession"
    lab = lab.loc[start:]
    fallback = build_regime_labels(usrec, gdp, potential, min_duration, start)
    after = lab.index > down_src.dropna().index.max()
    lab[after] = fallback.reindex(lab.index)[after]
    lab = _merge_short_runs(lab.dropna(), min_duration)
    lab.name = "regime"
    lab.index.name = "date"
    return lab


def build_regime_labels(usrec: pd.Series, gdp: pd.Series, potential: pd.Series,
                        min_duration: int = 6, start: str = "1960-01-01") -> pd.Series:
    """
    Monthly regime labels from hindsight data:
      Recession   NBER recession month
      Recovery    output gap < 0 and higher than 12 months earlier
      Expansion   output gap >= 0 and higher than 12 months earlier
      Late-cycle  output gap >= 0 and lower than 12 months earlier
      Slowdown    output gap < 0 and lower than 12 months earlier (no recession)
    Non-recession runs shorter than min_duration months join the run before them.
    """
    gap = output_gap_monthly(gdp, potential)
    d12 = gap.diff(12)
    rec = _monthly(usrec).reindex(gap.index)
    lab = pd.Series(np.where(gap >= 0, np.where(d12 > 0, "Expansion", "Late-cycle"),
                             np.where(d12 > 0, "Recovery", "Slowdown")), index=gap.index, dtype=object)
    lab[d12.isna()] = None
    lab[rec == 1] = "Recession"
    lab = lab.loc[start:].dropna()
    lab = _merge_short_runs(lab, min_duration)
    lab.name = "regime"
    lab.index.name = "date"
    return lab


# =============================================================================
# 3. Change-size confidence (relative to the indicator's own past moves)
# =============================================================================

def change_confidence(abs_change: float, past_abs_changes: np.ndarray) -> float:
    """Share of past moves (same window) smaller than this one: 0 = a tiny move, 1 = bigger than any before."""
    past = past_abs_changes[np.isfinite(past_abs_changes)]
    if past.size == 0 or not np.isfinite(abs_change):
        return 1.0
    return float((np.sum(past < abs_change) + 0.5 * np.sum(past == abs_change)) / past.size)


def confirmed_levels(x: pd.Series, window: int, min_history: int = 36) -> Tuple[pd.Series, pd.Series]:
    """
    The level the model acts on. Each month it moves from last month's confirmed level toward the new
    reading by a fraction equal to the change-size confidence of the gap between them, judged against
    the indicator's past |changes over `window` months| up to that month (no look-ahead).
    A small wobble across a threshold barely moves it; a large or persistent move carries through.
    """
    values = x.to_numpy(dtype=float)
    past_changes = np.abs(x - x.shift(window)).to_numpy(dtype=float)
    eff = np.full(len(values), np.nan)
    conf = np.full(len(values), np.nan)
    prev = np.nan
    for t, v in enumerate(values):
        if not np.isfinite(v):
            eff[t] = prev
            continue
        history = past_changes[: t + 1]
        history = history[np.isfinite(history)]
        if not np.isfinite(prev) or history.size < min_history:
            c = 1.0
        else:
            c = change_confidence(abs(v - prev), history)
        prev = v if not np.isfinite(prev) else prev + c * (v - prev)
        eff[t], conf[t] = prev, c
    return pd.Series(eff, index=x.index, name=x.name), pd.Series(conf, index=x.index, name=x.name)


def confirmed_panel(pit: pd.DataFrame, min_history: int = 36) -> Tuple[pd.DataFrame, pd.DataFrame]:
    effs, confs = {}, {}
    for ind in INDICATORS:
        if ind.name in pit:
            effs[ind.name], confs[ind.name] = confirmed_levels(pit[ind.name], ind.change_window, min_history)
    return pd.DataFrame(effs), pd.DataFrame(confs)


# =============================================================================
# 4. Likelihoods and transition matrix (fitted on labelled history only)
# =============================================================================

def _t_logpdf(x: np.ndarray, loc: float, scale: float, dof: float) -> np.ndarray:
    z = (x - loc) / scale
    return (math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi) - math.log(scale)
            - (dof + 1) / 2 * np.log1p(z * z / dof))


def _robust_loc_scale(v: np.ndarray) -> Tuple[float, float]:
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return float(q50), float((q75 - q25) / 1.349)


@dataclass
class FittedModel:
    params: Dict[Tuple[str, str], Tuple[float, float]]   # (indicator, regime) -> (loc, scale)
    transition: pd.DataFrame                              # rows = from, columns = to
    fitted_through: Optional[pd.Timestamp]
    episodes: Dict[str, int]
    vote_probs: Optional[pd.DataFrame] = None             # rows = regime, columns = votes 0..3


def fit_model(panel: pd.DataFrame, labels: pd.Series, p: RegimeEliminationParams,
              through: Optional[pd.Timestamp] = None) -> FittedModel:
    """Fit per-regime Student-t parameters and the transition matrix on labelled months up to `through`."""
    lab = labels if through is None else labels.loc[:through]
    runs = (lab != lab.shift()).cumsum()
    episodes = {r: int(lab.groupby(runs).first().eq(r).sum()) for r in REGIMES}
    params: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for ind in INDICATORS:
        if ind.name not in panel:
            continue
        x = panel[ind.name].reindex(lab.index)
        ok = x.notna()
        if ok.sum() < 24:
            continue
        loc_all, scale_all = _robust_loc_scale(x[ok].to_numpy())
        scale_all = max(scale_all, 1e-6)
        rev = p.revision_noise.get(ind.name, 0.0)
        for r in REGIMES:
            v = x[ok & (lab == r)].to_numpy()
            n_ep = int(lab[ok].groupby(runs[ok]).first().eq(r).sum())
            if v.size >= 6 and n_ep >= 1:
                loc_r, scale_r = _robust_loc_scale(v)
                w = n_ep / (n_ep + p.shrink_episodes)
            else:
                loc_r, scale_r, w = loc_all, scale_all, 0.0
            loc = w * loc_r + (1 - w) * loc_all
            scale = math.sqrt(w * scale_r ** 2 + (1 - w) * scale_all ** 2)
            scale = max(scale, p.min_scale_frac * scale_all)
            params[(ind.name, r)] = (loc, math.sqrt(scale ** 2 + rev ** 2))
    vote_probs = None
    if p.use_recession_vote and RECESSION_VOTE_COLUMN in panel:
        v = panel[RECESSION_VOTE_COLUMN].reindex(lab.index)
        ok = v.notna()
        if ok.sum() >= 24:
            vc = pd.crosstab(lab[ok], v[ok].astype(int)).reindex(index=list(REGIMES), columns=range(4)).fillna(0)
            vc = vc + p.vote_prior_count
            vote_probs = vc.div(vc.sum(axis=1), axis=0)
            vote_probs = (1 - p.vote_uniform_mix) * vote_probs + p.vote_uniform_mix / vote_probs.shape[1]
    counts = pd.crosstab(lab.shift(), lab).reindex(index=list(REGIMES), columns=list(REGIMES)).fillna(0)
    counts = counts + p.transition_prior_count
    transition = counts.div(counts.sum(axis=1), axis=0)
    return FittedModel(params, transition, lab.index.max() if len(lab) else None, episodes, vote_probs)


def evidence_by_family(row: pd.Series, model: FittedModel, p: RegimeEliminationParams) -> pd.DataFrame:
    """Log-likelihood per regime from each family (mean over the family's available indicators)."""
    per_ind: Dict[str, np.ndarray] = {}
    for ind in INDICATORS:
        v = row.get(ind.name, np.nan)
        if not np.isfinite(v) or (ind.name, REGIMES[0]) not in model.params:
            continue
        per_ind[ind.name] = np.array([
            _t_logpdf(np.array([v]), *model.params[(ind.name, r)], p.t_dof)[0] for r in REGIMES])
    fams: Dict[str, List[np.ndarray]] = {}
    for name, ll in per_ind.items():
        fams.setdefault(INDICATOR_BY_NAME[name].family, []).append(ll)
    votes = row.get(RECESSION_VOTE_COLUMN, np.nan)
    if model.vote_probs is not None and np.isfinite(votes):
        fams[RECESSION_VOTE_FAMILY] = [np.log(model.vote_probs[int(votes)].reindex(list(REGIMES)).to_numpy())]
    return pd.DataFrame({f: np.mean(lls, axis=0) for f, lls in fams.items()}, index=list(REGIMES)).T


def indicator_loglik(row: pd.Series, model: FittedModel, p: RegimeEliminationParams) -> pd.DataFrame:
    rows = {}
    for ind in INDICATORS:
        v = row.get(ind.name, np.nan)
        if np.isfinite(v) and (ind.name, REGIMES[0]) in model.params:
            rows[ind.name] = [_t_logpdf(np.array([v]), *model.params[(ind.name, r)], p.t_dof)[0] for r in REGIMES]
    return pd.DataFrame(rows, index=list(REGIMES)).T


# =============================================================================
# 5. Forward filter, elimination and tilt strength
# =============================================================================

def filter_step(prior: np.ndarray, transition: pd.DataFrame, family_ll: pd.DataFrame,
                p: RegimeEliminationParams) -> np.ndarray:
    predicted = prior @ transition.to_numpy()
    total = family_ll.sum(axis=0).to_numpy() * p.evidence_temperature if len(family_ll) else np.zeros(len(REGIMES))
    log_post = np.log(predicted) + total - np.max(total)
    post = np.exp(log_post - np.max(log_post))
    post /= post.sum()
    post = np.maximum(post, p.probability_floor)
    return post / post.sum()


def tilt_strength(prob: np.ndarray | float, k: float = 3.0) -> np.ndarray | float:
    """(e^(k p) - 1) / (e^k - 1): 0 at p = 0, 1 at p = 1, small while uncertain, exponential as confidence grows."""
    return np.expm1(k * np.asarray(prob)) / math.expm1(k)


def run_filter(confirmed: pd.DataFrame, labels: pd.Series, p: RegimeEliminationParams,
               start: str = "1980-01-31", refit_every_months: int = 12,
               model_panel: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, FittedModel]:
    """
    Walk forward month by month. The model is refitted every `refit_every_months` on labels at least
    `label_lag_months` old and on the indicators as the model saw them (confirmed levels), so no month
    is scored with information from its own future.
    """
    fit_panel = confirmed if model_panel is None else model_panel
    dates = confirmed.loc[start:].index
    post = None
    model: Optional[FittedModel] = None
    rows = []
    for i, t in enumerate(dates):
        if model is None or i % refit_every_months == 0:
            through = t - pd.offsets.MonthEnd(p.label_lag_months)
            model = fit_model(fit_panel.loc[:through], labels, p, through=through)
            if post is None:
                stationary = model.transition.sum(axis=0).to_numpy()
                post = stationary / stationary.sum()
        fam = evidence_by_family(confirmed.loc[t], model, p)
        post = filter_step(post, model.transition, fam, p)
        rows.append(pd.Series(post, index=list(REGIMES), name=t))
    probs = pd.DataFrame(rows)
    probs.index.name = "date"
    return probs, model


def summarise_state(probs_row: pd.Series, p: RegimeEliminationParams) -> Dict[str, object]:
    ruled_out = [r for r in REGIMES if probs_row[r] < p.rule_out_below]
    strengths = tilt_strength(probs_row[list(REGIMES)].to_numpy(), p.tilt_k)
    return {
        "as_of": probs_row.name.strftime("%Y-%m-%d"),
        "regime_probabilities": {r: round(float(probs_row[r]), 4) for r in REGIMES},
        "ruled_out": ruled_out,
        "survivors": [r for r in REGIMES if r not in ruled_out],
        "tilt_strength": {r: round(float(s), 4) for r, s in zip(REGIMES, strengths)},
    }


def evaluate(probs: pd.DataFrame, labels: pd.Series, p: RegimeEliminationParams) -> Dict[str, object]:
    """Score the walk-forward probabilities against the hindsight labels."""
    common = probs.index.intersection(labels.index)
    pr, lab = probs.loc[common], labels.loc[common]
    p_true = np.array([pr.at[d, lab[d]] for d in common])
    ruled = pr < p.rule_out_below
    true_ruled = np.array([ruled.at[d, lab[d]] for d in common])
    by_regime = {}
    for r in REGIMES:
        m = (lab == r).to_numpy()
        if m.any():
            by_regime[r] = {
                "months": int(m.sum()),
                "mean_prob_on_true_regime": round(float(p_true[m].mean()), 3),
                "true_regime_ruled_out_pct": round(100 * float(true_ruled[m].mean()), 1),
                "ruled_out_when_false_pct": round(100 * float(ruled.loc[lab != r, r].mean()), 1),
            }
    return {
        "months_scored": int(len(common)),
        "from": common.min().strftime("%Y-%m"),
        "to": common.max().strftime("%Y-%m"),
        "true_regime_ruled_out_pct": round(100 * float(true_ruled.mean()), 1),
        "mean_survivors": round(float((~ruled).sum(axis=1).mean()), 2),
        "mean_prob_on_true_regime": round(float(p_true.mean()), 3),
        "top_regime_hit_rate_pct": round(100 * float((pr.idxmax(axis=1) == lab).mean()), 1),
        "log_score": round(float(np.mean(np.log(p_true))), 3),
        "by_regime": by_regime,
    }


# =============================================================================
# 6. Revision noise from first releases (needs a free FRED API key)
# =============================================================================

def parse_fred_first_release_json(content: bytes, series_id: str) -> pd.Series:
    obs = json.loads(content)["observations"]
    s = pd.Series({o["date"]: o["value"] for o in obs}, name=series_id)
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    s.index.name = "date"
    return s.sort_index()


def download_first_releases(api_key: str, series_ids: List[str],
                            get: Optional[Callable[[str, Dict[str, str]], bytes]] = None) -> Dict[str, pd.Series]:
    """Each observation as first published (FRED/ALFRED output_type=4). The key goes only in request params."""
    if get is None:
        from agent_market_data import FreeDataSources
        src = FreeDataSources()
        get = src._get
    out = {}
    for sid in series_ids:
        content = get(FRED_API_OBS_URL, {
            "series_id": sid, "api_key": api_key, "file_type": "json", "output_type": "4",
            "realtime_start": "1776-07-04", "realtime_end": "9999-12-31"})
        out[sid] = parse_fred_first_release_json(content, sid)
    return out


def estimate_revision_noise(raw_latest: Mapping[str, pd.Series], raw_first: Mapping[str, pd.Series]) -> Dict[str, float]:
    """Std. dev. of (latest - first-release) for each revised indicator, in the indicator's own units."""
    latest = build_indicator_panel(raw_latest)
    mixed = dict(raw_latest)
    mixed.update({k: v for k, v in raw_first.items() if v is not None and len(v)})
    first = build_indicator_panel(mixed)
    noise = {}
    for ind in INDICATORS:
        if not ind.revised or not any(s in raw_first for s in ind.sources):
            continue
        d = (latest[ind.name] - first[ind.name]).dropna()
        if len(d) >= 24:
            noise[ind.name] = float(d.std())
    return noise


# =============================================================================
# 7. End to end
# =============================================================================

def run_regime_elimination(raw: Mapping[str, pd.Series], p: Optional[RegimeEliminationParams] = None,
                           eval_start: str = "1980-01-31") -> Dict[str, object]:
    p = p or RegimeEliminationParams()
    if p.label_source == "nber_oecd" and raw.get("USARECM") is not None and len(raw["USARECM"]):
        labels = build_regime_labels_published(raw["USREC"], raw["USARECM"], raw["GDPC1"], raw["GDPPOT"],
                                               p.label_min_duration_months)
    else:
        labels = build_regime_labels(raw["USREC"], raw["GDPC1"], raw["GDPPOT"], p.label_min_duration_months)
    pit = point_in_time(build_indicator_panel(raw))
    confirmed, confidence = confirmed_panel(pit, p.change_min_history)
    if p.use_recession_vote:
        # the vote is already a discrete call, so it skips the change-size smoothing
        votes = recession_vote_count(raw, p.vote_min_available)
        confirmed = confirmed.join(votes, how="left") if len(votes) else confirmed
    probs, model = run_filter(confirmed, labels, p, start=eval_start)
    latest = probs.iloc[-1]
    t = latest.name
    ind_ll = indicator_loglik(confirmed.loc[t], model, p)
    vetoes = {name: [r for r in REGIMES if ll[r] - ll.max() < math.log(p.rule_out_below)]
              for name, ll in ind_ll.iterrows()}
    state = summarise_state(latest, p)
    state["indicators"] = {
        ind.name: {
            "reading": None if pd.isna(pit.at[t, ind.name]) else round(float(pit.at[t, ind.name]), 3),
            "confirmed_level": None if pd.isna(confirmed.at[t, ind.name]) else round(float(confirmed.at[t, ind.name]), 3),
            "change_confidence": None if pd.isna(confidence.at[t, ind.name]) else round(float(confidence.at[t, ind.name]), 3),
            "disfavours": vetoes.get(ind.name, []),
        } for ind in INDICATORS
    }
    if RECESSION_VOTE_COLUMN in confirmed and model.vote_probs is not None:
        v = confirmed.at[t, RECESSION_VOTE_COLUMN]
        state["recession_vote"] = {
            "votes": None if pd.isna(v) else int(v),
            "rules": [f"{sid} {op} {thr:g} (published {lag}m later)" for sid, op, thr, lag in RECESSION_VOTE_RULES],
        }
    state["revision_noise"] = p.revision_noise or "not estimated: set FRED_API_KEY to use first-release data"
    return {"state": state, "probabilities": probs, "labels": labels, "evaluation": evaluate(probs, labels, p),
            "point_in_time": pit, "confirmed": confirmed, "change_confidence": confidence, "model": model}


def main(out_dir: str = "data/regime_elimination") -> Dict[str, object]:
    logging.basicConfig(level=logging.INFO)
    raw = download_raw_series()
    p = RegimeEliminationParams()
    key = os.environ.get("FRED_API_KEY")
    if key:
        revised_ids = sorted({s for i in INDICATORS if i.revised for s in i.sources} - {"NROU"})
        p.revision_noise = estimate_revision_noise(raw, download_first_releases(key, revised_ids))
    else:
        logger.warning("FRED_API_KEY not set: revision noise taken as zero.")
    result = run_regime_elimination(raw, p)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result["probabilities"].to_csv(out / "regime_probabilities.csv")
    result["labels"].to_csv(out / "regime_labels.csv")
    (out / "regime_state.json").write_text(json.dumps(result["state"], indent=2))
    (out / "evaluation.json").write_text(json.dumps(result["evaluation"], indent=2))
    print(json.dumps({"state": result["state"], "evaluation": result["evaluation"]}, indent=2))
    return result


if __name__ == "__main__":
    main()
