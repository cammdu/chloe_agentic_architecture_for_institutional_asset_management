"""Answer keys: the hindsight "truth" each month is scored against, fixed before any model is fitted.

Cycle key (4 phases), decided 2 Dec 2026, amended the same day after the replica check
----------------------------------------------------------------------------------------
    gap_q      = 100 * (GDPC1_q / GDPPOT_q - 1)              CBO output gap, %, quarterly, latest vintage
    gap_m      = gap_q placed at each quarter's middle month, linearly interpolated between them
    smooth_m   = HP(gap_m; lambda = 13.93)                   removes wiggles shorter than about 12 months,
                                                             the OECD's own smoothing cut-off
    peaks, troughs = BryBoschan(smooth_m; window=5, min_phase=9, min_cycle=24)   OECD-style rules
    replica_m  = 1 if  peak < m <= next trough               (OECD convention: month after peak to trough)
    downturn_m = USARECM_m   for m <= 2022-09                (published OECD dates wherever they exist)
                 replica_m   for m >  2022-09                (our replica only after the OECD stopped)

    Replica check result (1980-01..2022-09, agreement of downturn-or-recession with USARECM):
        pre-registered spec (raw gap, 5/15 rules) 78.8%;  OECD-style spec above 84.4%; the 85% bar
        was missed, so Chloe chose the splice (2 Dec 2026). Both series show no downturn at the seam.

    phase_m = Recession   if USREC_m = 1                     (NBER, always overrides)
              Late-cycle  if downturn_m = 1
              Recovery    if gap_m <  0
              Expansion   if gap_m >= 0

    Replica check (pre-registered): over 1980-01..2022-09 the downturn-or-recession indicator must
    agree with the OECD growth-cycle indicator USARECM on >= 85% of months before the key is extended.

Inflation key (High / Low), decided 2 Dec 2026
----------------------------------------------
    pi_m   = 100 * (P_m / P_{m-12} - 1)                      12-month inflation, %
    raw_m  = 1 if pi_m > 2.0 else 0                           above the 2% target
    state_m changes only when raw has differed from it for 6 consecutive months; the change is then
    dated to the first of those 6 months (persistence rule, so one-month blips are not switches).

Label availability
------------------
    A label for month m may be used to train a model at decision date t only if t >= end(m) + 24 months.
    24 months covers every NBER announcement since 1980 (the longest was 21 months, the July 2021
    announcement of the April 2020 trough) and gives Bry-Boschan turns time to settle.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

PHASES: Tuple[str, ...] = ("Recovery", "Expansion", "Late-cycle", "Recession")
INFLATION_STATES: Tuple[str, ...] = ("Low", "High")
LABEL_LAG_MONTHS: int = 24
INFLATION_THRESHOLD: float = 2.0
INFLATION_PERSISTENCE: int = 6
REPLICA_MIN_AGREEMENT: float = 0.85


# =============================================================================
# Helpers
# =============================================================================

def to_month_end(s: pd.Series) -> pd.Series:
    """Re-index a monthly series dated on the 1st to month-end dates."""
    s = s.dropna().sort_index()
    s.index = pd.to_datetime(s.index) + pd.offsets.MonthEnd(0)
    return s[~s.index.duplicated(keep="last")]


def quarterly_to_monthly(q: pd.Series) -> pd.Series:
    """Place each quarterly value (dated on the quarter's 1st day) at its middle month-end, then
    interpolate linearly between those points. No extrapolation past the last quarter."""
    q = q.dropna().sort_index()
    idx = pd.to_datetime(q.index) + pd.offsets.MonthEnd(2)    # 1 Jan -> 28/29 Feb (middle month of Q1)
    mid = pd.Series(q.values, index=idx)
    full = pd.date_range(mid.index.min(), mid.index.max(), freq="ME")
    return mid.reindex(full).interpolate(method="linear", limit_area="inside")


def yoy(index: pd.Series) -> pd.Series:
    """12-month % change: 100 * (P_m / P_{m-12} - 1)."""
    m = to_month_end(index)
    m = m.asfreq("ME")
    return (100.0 * (m / m.shift(12) - 1.0)).dropna()


# =============================================================================
# Bry-Boschan turning points (monthly version, as used by the OECD and NBER-style datings)
# =============================================================================

@dataclass(frozen=True)
class Turn:
    date: pd.Timestamp
    kind: str      # "P" peak or "T" trough
    value: float


def bry_boschan(x: pd.Series, window: int = 5, min_phase: int = 5, min_cycle: int = 15) -> List[Turn]:
    """Dated peaks and troughs of a monthly series.

    Rules (Bry and Boschan 1971, simplified as in Harding and Pagan 2002):
      1. Candidate peak at m if x_m = max(x_{m-window} .. x_{m+window}); trough likewise with min.
      2. Turns must alternate P, T, P, ...; of two same-type candidates in a row keep the more extreme
         (the higher peak / the lower trough).
      3. Each phase (peak->trough or trough->peak) lasts >= min_phase months.
      4. Each full cycle (peak->peak or trough->trough) lasts >= min_cycle months.
      5. No turn within `window` months of either end of the sample (it could not yet be confirmed).
    Rules 2-4 are applied repeatedly until nothing changes, removing the pair that violates them with
    the smaller amplitude |x_P - x_T|.
    """
    x = x.dropna()
    v = x.values
    n = len(v)
    cands: List[Turn] = []
    for i in range(window, n - window):
        seg = v[i - window: i + window + 1]
        if v[i] == seg.max() and (seg == v[i]).sum() == 1:
            cands.append(Turn(x.index[i], "P", float(v[i])))
        elif v[i] == seg.min() and (seg == v[i]).sum() == 1:
            cands.append(Turn(x.index[i], "T", float(v[i])))

    def months(a: Turn, b: Turn) -> int:
        return (b.date.year - a.date.year) * 12 + (b.date.month - a.date.month)

    changed = True
    turns = cands
    while changed:
        changed = False
        # Rule 2: alternation
        alt: List[Turn] = []
        for t in turns:
            if alt and alt[-1].kind == t.kind:
                better = (t.value > alt[-1].value) if t.kind == "P" else (t.value < alt[-1].value)
                if better:
                    alt[-1] = t
                continue
            alt.append(t)
        changed = len(alt) != len(turns)
        turns = alt
        # Rules 3 and 4: drop the weakest offending adjacent pair, one at a time
        worst, worst_amp = None, np.inf
        for i in range(len(turns) - 1):
            a, b = turns[i], turns[i + 1]
            bad = months(a, b) < min_phase
            if i + 2 < len(turns):
                bad = bad or months(a, turns[i + 2]) < min_cycle
            if bad and abs(a.value - b.value) < worst_amp:
                worst, worst_amp = i, abs(a.value - b.value)
        if worst is not None:
            del turns[worst: worst + 2]
            changed = True
    return turns


def downturn_indicator(x: pd.Series, turns: List[Turn]) -> pd.Series:
    """1 for months after a peak up to and including the next trough, else 0 (OECD convention).
    Months after the last turn take the phase implied by that turn (after a peak: downturn)."""
    d = pd.Series(0, index=x.dropna().index, dtype=int)
    for i, t in enumerate(turns):
        if t.kind != "P":
            continue
        end = turns[i + 1].date if i + 1 < len(turns) else d.index[-1]
        d[(d.index > t.date) & (d.index <= end)] = 1
    return d


# =============================================================================
# Cycle key
# =============================================================================

OECD_LAST_MONTH = pd.Timestamp("2022-09-30")
HP_SMOOTH_LAMBDA = 13.93


def hp_trend(y: pd.Series, lam: float) -> pd.Series:
    """Hodrick-Prescott trend: argmin_tau sum (y_t - tau_t)^2 + lam * sum (tau_{t+1} - 2 tau_t + tau_{t-1})^2,
    solved exactly as tau = (I + lam * D'D)^-1 y with D the (n-2) x n second-difference matrix."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    n = len(y)
    D = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    tau = spsolve((sparse.eye(n) + lam * (D.T @ D)).tocsc(), y.to_numpy(float))
    return pd.Series(tau, index=y.index)


def cycle_key(gdp: pd.Series, potential: pd.Series, usrec: pd.Series, usarecm: pd.Series | None = None,
              window: int = 5, min_phase: int = 9, min_cycle: int = 24,
              smooth_lambda: float | None = HP_SMOOTH_LAMBDA, splice_until: pd.Timestamp = OECD_LAST_MONTH) -> pd.DataFrame:
    """Monthly phase labels. Inputs are latest-vintage FRED series (GDPC1, GDPPOT, USREC, USARECM).
    With usarecm=None the replica is used for every month (used for the replica check itself)."""
    gap_q = 100.0 * (gdp / potential.reindex(gdp.index) - 1.0)
    gap = quarterly_to_monthly(gap_q.dropna())
    dated = hp_trend(gap, smooth_lambda) if smooth_lambda else gap
    turns = bry_boschan(dated, window, min_phase, min_cycle)
    replica = downturn_indicator(dated, turns)
    down = replica.copy()
    if usarecm is not None:
        oecd = to_month_end(usarecm).astype(int).reindex(gap.index)
        use = (gap.index <= splice_until) & oecd.notna()
        down[use] = oecd[use].astype(int)
    rec = to_month_end(usrec).reindex(gap.index).fillna(0).astype(int)
    phase = np.where(rec == 1, "Recession",
             np.where(down == 1, "Late-cycle",
              np.where(gap < 0, "Recovery", "Expansion")))
    out = pd.DataFrame({"gap": gap, "downturn": down, "replica": replica, "nber": rec, "phase": phase},
                       index=gap.index)
    out.attrs["turns"] = [(t.date.strftime("%Y-%m"), t.kind, round(t.value, 2)) for t in turns]
    return out


def replica_agreement(key: pd.DataFrame, usarecm: pd.Series,
                      start: str = "1980-01-31", end: str = "2022-09-30") -> float:
    """Share of months where (our downturn or NBER recession) equals the OECD growth-cycle indicator."""
    ours = ((key["replica"] == 1) | (key["nber"] == 1)).astype(int)
    oecd = to_month_end(usarecm).astype(int)
    j = pd.concat([ours, oecd], axis=1, join="inner").loc[start:end]
    return float((j.iloc[:, 0] == j.iloc[:, 1]).mean())


# =============================================================================
# Inflation key
# =============================================================================

def inflation_key(pi: pd.Series, threshold: float = INFLATION_THRESHOLD,
                  persistence: int = INFLATION_PERSISTENCE) -> pd.Series:
    """High (1) / Low (0) with the persistence rule described in the module docstring."""
    pi = pi.dropna()
    raw = (pi > threshold).astype(int).values
    state = np.empty_like(raw)
    cur, run = raw[0], 0
    for i, r in enumerate(raw):
        state[i] = cur
        if r != cur:
            run += 1
            if run >= persistence:
                cur = r
                state[i - persistence + 1: i + 1] = r     # date the switch to the first month of the run
                run = 0
        else:
            run = 0
    return pd.Series(state, index=pi.index, name="inflation_high")


def switches(state: pd.Series) -> pd.Series:
    """Months where the state changed, +1 = Low->High, -1 = High->Low."""
    d = state.diff()
    return d[d.fillna(0) != 0].astype(int)


# =============================================================================
# Label availability (no look-ahead in training)
# =============================================================================

def label_known_by(label_months: pd.DatetimeIndex, decision_date: pd.Timestamp,
                   lag_months: int = LABEL_LAG_MONTHS) -> np.ndarray:
    """Boolean mask: which labelled months may be used for training at decision_date.
    Condition: decision_date >= month_end(m) + lag_months."""
    cutoff = (pd.Timestamp(decision_date) + pd.offsets.MonthEnd(0)) - pd.DateOffset(months=lag_months)
    return np.asarray(label_months <= cutoff + pd.offsets.MonthEnd(0))
