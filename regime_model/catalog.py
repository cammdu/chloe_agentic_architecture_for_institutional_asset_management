"""Every series the regime model reads, with its role and how it is published.

lag_days is the typical gap between the end of the reference period and the
first release. It is only used for months before a series has ALFRED vintages;
from the first vintage on, the actual release dates are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SeriesSpec:
    fred_id: str
    role: str            # cycle | labour | driver | inflation_state | inflation_evidence | g7 | key
    freq: str            # D, W, M, Q
    revised: bool        # True if first releases are later revised
    lag_days: int        # typical days from end of reference period to first release
    description: str
    growth: bool = False  # revisions are judged on % changes (index levels), not levels
    first_release_only: bool = False  # weekly series revised every week: keep each value's first print


CATALOG: Tuple[SeriesSpec, ...] = (
    # Cycle factor: Chauvet's four coincident series
    SeriesSpec("PAYEMS", "cycle", "M", True, 7, "Nonfarm payrolls, thousands", growth=True),
    SeriesSpec("INDPRO", "cycle", "M", True, 16, "Industrial production index", growth=True),
    SeriesSpec("W875RX1", "cycle", "M", True, 28, "Real personal income excluding transfers", growth=True),
    SeriesSpec("CMRMTSPL", "cycle", "M", True, 55, "Real manufacturing and trade sales", growth=True),
    # Labour factor (added only if it earns its place)
    SeriesSpec("UNRATE", "labour", "M", True, 7, "Unemployment rate, %"),
    SeriesSpec("NROU", "labour", "Q", True, 30, "CBO noncyclical rate of unemployment, %"),
    SeriesSpec("ICSA", "labour", "W", True, 5, "Initial jobless claims, weekly", growth=True, first_release_only=True),
    # Drivers of the cycle switch odds (market data, never revised)
    SeriesSpec("GS10", "driver", "M", False, 0, "10-year Treasury yield, monthly average"),
    SeriesSpec("TB3MS", "driver", "M", False, 0, "3-month Treasury bill, monthly average"),
    SeriesSpec("BAA", "driver", "M", False, 0, "Moody's Baa corporate yield, monthly average"),
    SeriesSpec("FEDFUNDS", "driver", "M", False, 0, "Effective federal funds rate, monthly average"),
    SeriesSpec("NFCI", "driver", "W", True, 5, "Chicago Fed National Financial Conditions Index", first_release_only=True),
    # Inflation state and evidence
    SeriesSpec("PCEPILFE", "inflation_state", "M", True, 30, "Core PCE price index", growth=True),
    SeriesSpec("CPILFESL", "inflation_evidence", "M", True, 13, "Core CPI index", growth=True),
    SeriesSpec("CPIAUCSL", "inflation_evidence", "M", True, 13, "Headline CPI index", growth=True),
    SeriesSpec("WTISPLC", "inflation_evidence", "M", False, 0, "WTI spot oil price, monthly average"),
    SeriesSpec("MICH", "inflation_evidence", "M", False, 0, "Michigan 1-year inflation expectations"),
    SeriesSpec("T5YIE", "inflation_evidence", "D", False, 0, "5-year breakeven inflation"),
    # G7 core CPI, year-on-year %, for partial pooling
    SeriesSpec("CPGRLE01CAM659N", "g7", "M", False, 20, "Canada core CPI, yoy %"),
    SeriesSpec("CPGRLE01GBM659N", "g7", "M", False, 20, "UK core CPI, yoy %"),
    SeriesSpec("CPGRLE01DEM659N", "g7", "M", False, 20, "Germany core CPI, yoy %"),
    SeriesSpec("CPGRLE01FRM659N", "g7", "M", False, 20, "France core CPI, yoy %"),
    SeriesSpec("CPGRLE01ITM659N", "g7", "M", False, 20, "Italy core CPI, yoy %"),
    SeriesSpec("CPGRLE01JPM659N", "g7", "M", False, 20, "Japan core CPI, yoy %"),
    # Answer-key inputs (scored against, never used as evidence)
    SeriesSpec("USREC", "key", "M", False, 0, "NBER recession indicator"),
    SeriesSpec("USARECM", "key", "M", False, 0, "OECD US growth-cycle downturn indicator"),
    SeriesSpec("GDPC1", "key", "Q", True, 30, "Real GDP", growth=True),
    SeriesSpec("GDPPOT", "key", "Q", True, 30, "CBO real potential GDP", growth=True),
)

BY_ID: Dict[str, SeriesSpec] = {s.fred_id: s for s in CATALOG}
