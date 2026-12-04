"""Real-time cycle key: the cycle classification as it could have been computed on a given date.

Two keys, kept strictly separate (Chloe, 2 Dec 2026):
    final reference key   answer_keys.cycle_key on today's data           -> scores historical forecasts only
    real-time key         realtime_cycle_key(store, d) on data as of d     -> persistence inputs and the
                                                                              training labels of each refit
The regime definitions are identical (answer_keys.cycle_key, same parameters); only the inputs differ:
    gap      GDPC1 and GDPPOT vintages as of d (ALFRED; real-time from Dec 1991 and Jan 1991)
    NBER     a month is a recession month only once the NBER had announced it by d:
                 recession months = peak + 1 ... trough (USREC convention)
                 peak announced by d, trough not yet announced -> recession through the latest month
             announcement dates from the NBER Business Cycle Dating Committee announcements page
             (nber.org/research/business-cycle-dating/business-cycle-dating-committee-announcements)
    OECD     no vintages exist. The OECD downturn dates are used only for months <= d - 24 months
             (answer_keys.LABEL_LAG_MONTHS), and the splice rule "OECD dates where published, replica
             after" then applies at d: splice_until = min(OECD_LAST_MONTH, d - 24 months). Remaining
             hindsight: those OECD months are today's version of the dates, not the version of date d.
Real-time evaluation therefore starts in 1992 (the first month with both GDP and potential GDP vintages).

Base-year fix (4 Dec 2026). When the BEA rebases real GDP (Jan 1996, Oct 1999, Dec 2003, Jul 2009, Jul 2013,
Jul 2018, Sep 2023) the CBO's potential GDP stays in the old chained dollars until its next rebased release,
so for 3-9 months the two vintages were in different units and the real-time gap was off by 4-25 points.
Test and fix, using only data known at d:
    u(G, P) = median over 1970Q1-1989Q4 of G(q) / P(q) - 1       long-run average gap of a vintage pair
    consistent pairs give |u| <= 1.8%; mismatched pairs give u >= 3.5%; threshold 2.5%
    if |u(GDPC1_d, GDPPOT_d)| > 2.5%:
        v      = the latest month-end before d with |u(GDPC1_v, GDPPOT_d)| <= 2.5%   (GDP in potential's units)
        f      = median over the last 5 years of common quarters of GDPC1_d(q) / GDPC1_v(q)   (old -> new units)
        GDPPOT = GDPPOT_d * f
"""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from .answer_keys import LABEL_LAG_MONTHS, OECD_LAST_MONTH, cycle_key, to_month_end
from .pit_data import PointInTimeStore

REALTIME_START = pd.Timestamp("1992-01-31")

# (turn month, kind, announcement date), 1980 onward
NBER_ANNOUNCEMENTS: List[Tuple[str, str, str]] = [
    ("1980-01", "peak", "1980-06-03"), ("1980-07", "trough", "1981-07-08"),
    ("1981-07", "peak", "1982-01-06"), ("1982-11", "trough", "1983-07-08"),
    ("1990-07", "peak", "1991-04-25"), ("1991-03", "trough", "1992-12-22"),
    ("2001-03", "peak", "2001-11-26"), ("2001-11", "trough", "2003-07-17"),
    ("2007-12", "peak", "2008-12-01"), ("2009-06", "trough", "2010-09-20"),
    ("2020-02", "peak", "2020-06-08"), ("2020-04", "trough", "2021-07-19"),
]
NBER_START = pd.Timestamp("1980-01-31")


def realtime_usrec(final_usrec: pd.Series, d: pd.Timestamp) -> pd.Series:
    """NBER recession indicator as known on date d. Before 1980 the final series is used (every turn
    before 1980 had been announced long before any decision date in this project)."""
    d = pd.Timestamp(d)
    final = to_month_end(final_usrec)
    idx = pd.date_range(final.index.min(), d + pd.offsets.MonthEnd(0), freq="ME")
    out = final.reindex(idx).fillna(0).astype(int)
    out[out.index >= NBER_START] = 0
    peaks = [pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m, k, a in NBER_ANNOUNCEMENTS
             if k == "peak" and pd.Timestamp(a) <= d]
    troughs = {pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m, k, a in NBER_ANNOUNCEMENTS
               if k == "trough" and pd.Timestamp(a) <= d}
    all_troughs = sorted(pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m, k, a in NBER_ANNOUNCEMENTS if k == "trough")
    for p in peaks:
        t = next((x for x in all_troughs if x > p), None)
        end = t if (t is not None and t in troughs) else idx[-1]
        out[(out.index > p) & (out.index <= end)] = 1
    return out


REBASE_THRESHOLD = 0.025
UNIT_WINDOW = ("1970-01-01", "1989-10-01")


def _unit_gap(gdp: pd.Series, pot: pd.Series) -> float:
    c = gdp.index.intersection(pot.index)
    c = c[(c >= UNIT_WINDOW[0]) & (c <= UNIT_WINDOW[1])]
    return float((gdp[c] / pot[c]).median() - 1.0) if len(c) else 0.0


def potential_in_gdp_units(store: PointInTimeStore, d: pd.Timestamp) -> pd.Series:
    """GDPPOT as of d, in the chained-dollar units of GDPC1 as of d (see the base-year fix above)."""
    d = pd.Timestamp(d)
    gdp, pot = store.as_of("GDPC1", d), store.as_of("GDPPOT", d)
    if abs(_unit_gap(gdp, pot)) <= REBASE_THRESHOLD:
        return pot
    for k in range(1, 25):
        v = d - pd.offsets.MonthEnd(k)
        old = store.as_of("GDPC1", v)
        if abs(_unit_gap(old, pot)) <= REBASE_THRESHOLD:
            c = gdp.index.intersection(old.index)
            c = c[c >= v - pd.DateOffset(years=5)]
            return pot * float((gdp[c] / old[c]).median())
    return pot


def realtime_cycle_key(store: PointInTimeStore, d: pd.Timestamp, final_usrec: pd.Series | None = None) -> pd.DataFrame:
    """answer_keys.cycle_key computed from data as known on date d (see module docstring)."""
    d = pd.Timestamp(d)
    final_usrec = final_usrec if final_usrec is not None else store.as_of("USREC", pd.Timestamp.today())
    cut = d - pd.DateOffset(months=LABEL_LAG_MONTHS)
    oecd = to_month_end(store.as_of("USARECM", d))
    oecd = oecd[oecd.index <= cut]
    return cycle_key(store.as_of("GDPC1", d), potential_in_gdp_units(store, d), realtime_usrec(final_usrec, d), oecd,
                     splice_until=min(OECD_LAST_MONTH, cut))
