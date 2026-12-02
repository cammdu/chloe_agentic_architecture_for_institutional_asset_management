"""Model inputs as known on a decision date (everything read through pit_data.as_of).

Cycle evidence e_t (cycle_model.py):
    f_t        latent activity factor from cycle_factor.py (filtered, ragged edge)
    gap_u_t    = UNRATE_t - NROU_t           NROU quarterly, linearly interpolated to months
    dgap_u_t   = gap_u_t - gap_u_{t-3}
Switch-odds drivers x_t (monthly averages; market data are never revised):
    curve_t    = GS10_t - TB3MS_t            pp
    spread_t   = BAA_t - GS10_t              pp
    nfci_t     = mean of weekly NFCI readings dated in month t, first prints (0 = average conditions)
"""
from __future__ import annotations

from typing import Tuple

import pandas as pd

from .answer_keys import quarterly_to_monthly, to_month_end
from .cycle_factor import COINCIDENT, FactorParams, filtered_factor, growth_panel
from .pit_data import PointInTimeStore


def factor_growth(store: PointInTimeStore, d: pd.Timestamp, start: str = "1960-01-01") -> pd.DataFrame:
    g = growth_panel({k: store.as_of(k, d) for k in COINCIDENT})
    return g[(g.index >= start) & (g.index < d)]


def cycle_evidence(store: PointInTimeStore, d: pd.Timestamp, fparams: FactorParams,
                   start: str = "1960-01-01") -> Tuple[pd.DataFrame, pd.Series]:
    g = factor_growth(store, d, start)
    F = filtered_factor(g, fparams)
    u = to_month_end(store.as_of("UNRATE", d))
    nrou = quarterly_to_monthly(store.as_of("NROU", d))
    gap_u = (u - nrou.reindex(u.index)).dropna()
    gap_u = gap_u[gap_u.index < d]
    e = pd.DataFrame({"f": F["f"], "gap_u": gap_u, "dgap_u": gap_u - gap_u.shift(3)})
    e = e[e.index >= start]
    # the factor's ragged edge can run one month past unemployment; keep months where all three exist
    return e.dropna(), F["f_var"]


def drivers(store: PointInTimeStore, d: pd.Timestamp) -> pd.DataFrame:
    gs10 = to_month_end(store.as_of("GS10", d))
    tb3 = to_month_end(store.as_of("TB3MS", d))
    baa = to_month_end(store.as_of("BAA", d))
    nfci_w = store.as_of("NFCI", d)
    nfci_w.index = pd.to_datetime(nfci_w.index)
    nfci = nfci_w.resample("ME").mean()
    x = pd.DataFrame({"curve": gs10 - tb3, "spread": baa - gs10, "nfci": nfci})
    # a month not yet covered by a published NFCI week carries the last reading forward;
    # before NFCI starts (1973) it is 0, average conditions (documented)
    x["nfci"] = x["nfci"].ffill().fillna(0.0)
    return x[x.index <= d].dropna(subset=["curve", "spread"])
