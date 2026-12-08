"""Monthly returns and signal inputs for the multi-asset relative TAA tests (Chloe, 4 Dec 2026). Free data only.

Sources (data/regime_model/market/):
    FRED  US Treasury yields DGS2/DGS5/DGS10 (daily, month-end), DTB3, Moody's AAA/BAA (monthly averages),
          OECD 10-year government yields IRLTLT01{cc}M156N and 3-month rates IR3TIB01{cc}M156N (monthly averages;
          Japan uses the call rate IRSTCI01JPM156N, which starts in 1985, the 3-month series only in 2002)
    Ken French  US market and RF (F-F_Research_Data_Factors.CSV); US size portfolios (Portfolios_Formed_on_ME.CSV);
          international country returns in USD with and without dividends (F-F_International_Countries[_Wout_Div])

Return formulas (decimals; month t):
    bond total return  r_t = [P(y_t; coupon y_{t-1}, T - 1/12) - 100 + 100 y_{t-1} / 12] / 100
                       P = semiannual par-bond price, T = 10 years (government), 20 years (Moody's corporates)
    bond excess        x_t = r_t - cash_{t-1} / 12     cash = local short rate (US: French RF, the 1-month T-bill)
                       Using the local short rate makes foreign bonds currency-hedged: the hedge earns the rate gap.
    equity excess      x_t = r_t(USD) - RF_t           unhedged USD returns as French publishes them
    equity carry       trailing 12-month dividend yield = sum_{k=0..11} (r_with_div - r_without_div)_{t-k}
    bond carry         y_t - cash_t          credit carry: y_t - GS10_t (the spread)
    bond value level   y_t                   credit value level: y_t - GS10_t
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

M = Path(__file__).resolve().parents[1] / "data" / "regime_model" / "market"
COUNTRIES = {"GB": "UK", "JP": "Japan", "DE": "Germany", "FR": "France", "IT": "Italy", "CA": "Canada"}


def fred(sid, how="last"):
    s = pd.read_csv(M / f"{sid}.csv", na_values=".", parse_dates=["date"]).dropna().set_index("date")["value"] / 100
    s = s.resample("ME").last() if how == "last" else s.resample("ME").mean()
    return s.dropna()


def par_price(y, coupon, years):
    n = int(round(years * 2)); c = coupon / 2 * 100; r = y / 2
    t = np.arange(1, n + 1)
    return float(np.sum(c / (1 + r) ** t) + 100 / (1 + r) ** n)


def bond_return(y: pd.Series, years: float) -> pd.Series:
    y = y.dropna()
    out = {}
    for p, d in zip(y.index[:-1], y.index[1:]):
        if (d.to_period("M") - p.to_period("M")).n == 1:
            out[d] = (par_price(y[d], y[p], years - 1 / 12) - 100 + 100 * y[p] / 12) / 100
    return pd.Series(out)


def french_factors():
    rows = []
    for line in (M / "F-F_Research_Data_Factors.CSV").read_text().splitlines()[4:]:
        if not line.strip() or not line[:6].isdigit():
            break
        p = [x.strip() for x in line.split(",")]
        rows.append((pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0), float(p[1]) / 100, float(p[4]) / 100))
    return pd.DataFrame(rows, columns=["date", "mkt_xs", "rf"]).set_index("date")


def french_table(text: str, title_start: str | None = None) -> pd.DataFrame:
    """First monthly block of a French CSV (or the block after a line starting with title_start)."""
    lines = text.splitlines()
    i = 0
    if title_start:
        i = next(k for k, l in enumerate(lines) if l.strip().lower().startswith(title_start.lower()))
    while not (lines[i].strip().startswith(",") or lines[i].lower().startswith("date")):
        i += 1
    cols = [c.strip() for c in lines[i].split(",")][1:]
    rows = []
    for l in lines[i + 1:]:
        p = [x.strip() for x in l.split(",")]
        if not p[0].isdigit() or len(p[0]) != 6:
            break
        rows.append([pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0)] +
                    [np.nan if v in ("", "-99.99", "-999") else float(v) / 100 for v in p[1:len(cols) + 1]])
    return pd.DataFrame(rows, columns=["date"] + cols).set_index("date")


def us_cash():
    """US 1-month T-bill from the French file; after it ends (Dec 2024) filled with FRED TB3MS / 12 (monthly average)."""
    rf = french_factors()["rf"]
    tb = fred("TB3MS", "mean") / 12
    return rf.combine_first(tb.loc[rf.index[-1]:].iloc[1:])


def us_universe():
    f = french_factors()
    rf = f["rf"]
    X, L, C = {}, {}, {}
    gs10 = fred("GS10", "mean")
    for m in (2, 5, 10):
        y = fred(f"DGS{m}")
        X[f"ust_{m}y"] = bond_return(y, m) - rf
        L[f"ust_{m}y"] = y; C[f"ust_{m}y"] = y - fred("DTB3")
    for k in ("AAA", "BAA"):
        y = fred(k, "mean")
        X[f"corp_{k.lower()}"] = bond_return(y, 20) - rf
        L[f"corp_{k.lower()}"] = y - gs10; C[f"corp_{k.lower()}"] = y - gs10
    size = M / "Portfolios_Formed_on_ME.CSV"
    if size.exists():
        T = french_table(size.read_text(errors="ignore"))     # first block: value-weighted returns
        X["us_large"] = T["Hi 30"] - rf; X["us_small"] = T["Lo 30"] - rf
        L["us_large"] = L["us_small"] = np.nan; C["us_large"] = C["us_small"] = np.nan
    classes = {a: ("equity" if a.startswith("us_") else "rates" if a.startswith("ust") else "credit") for a in X}
    return finish(X, L, C, classes)


def intl_universe():
    X, L, C = {}, {}, {}
    for cc in COUNTRIES:
        y = fred(f"IRLTLT01{cc}M156N", "mean")
        cash = fred("IRSTCI01JPM156N" if cc == "JP" else f"IR3TIB01{cc}M156N", "mean")
        X[f"bd_{cc}"] = bond_return(y, 10) - cash.shift(1).reindex(y.index) / 12
        L[f"bd_{cc}"] = y; C[f"bd_{cc}"] = y - cash
    eq_tot, eq_px = intl_equity()
    rf = us_cash()
    for cc, name in COUNTRIES.items():
        if name in eq_tot:
            X[f"eq_{cc}"] = eq_tot[name] - rf
            L[f"eq_{cc}"] = np.nan
            C[f"eq_{cc}"] = (eq_tot[name] - eq_px[name]).rolling(12, min_periods=12).sum()
    classes = {a: ("equity" if a.startswith("eq_") else "govt_bonds") for a in X}
    return finish(X, L, C, classes)


FRESH_COUNTRIES = {"AT": "Austria", "AU": "Austrlia", "BE": "Belgium", "DK": "Denmark", "FI": "Finland", "IE": "Ireland",
                   "NL": "Nethrlnd", "NZ": "NewZland", "NO": "Norway", "ES": "Spain", "SE": "Sweden", "CH": "Swtzrlnd"}


def country_universe(countries: dict):
    """As intl_universe, for any French country files that have OECD 10-year and 3-month rates (8 Dec 2026)."""
    X, L, C = {}, {}, {}
    for cc in countries:
        y = fred(f"IRLTLT01{cc}M156N", "mean")
        cash = fred(f"IR3TIB01{cc}M156N", "mean")
        X[f"bd_{cc}"] = bond_return(y, 10) - cash.shift(1).reindex(y.index) / 12
        L[f"bd_{cc}"] = y; C[f"bd_{cc}"] = y - cash
    eq_tot, eq_px = intl_equity()
    rf = us_cash()
    for cc, name in countries.items():
        if name in eq_tot:
            X[f"eq_{cc}"] = eq_tot[name] - rf
            L[f"eq_{cc}"] = np.nan
            C[f"eq_{cc}"] = (eq_tot[name] - eq_px[name]).rolling(12, min_periods=12).sum()
    classes = {a: ("equity" if a.startswith("eq_") else "govt_bonds") for a in X}
    return finish(X, L, C, classes)


def intl_equity():
    """Country market returns in USD with / without dividends: first block ("Value-Weight Dollar Returns, All 4 Data
    Items Not Reqd"), column Mkt, of each whitespace-delimited <Country>.Dat in the French international country files."""
    out = []
    for fn in ("F-F_International_Countries.zip", "F-F_International_Countries_Wout_Div.zip"):
        z = zipfile.ZipFile(M / fn)
        d = {}
        for name in z.namelist():
            lines = z.read(name).decode("latin-1").splitlines()
            i = next(k for k, l in enumerate(lines) if l.split()[:1] == ["Mkt"])
            rows = {}
            for l in lines[i + 1:]:
                p = l.split()
                if not p or not p[0].isdigit() or len(p[0]) != 6:
                    break
                v = float(p[1])
                rows[pd.Timestamp(p[0][:4] + "-" + p[0][4:] + "-01") + pd.offsets.MonthEnd(0)] = np.nan if v <= -99 else v / 100
            d[Path(name).stem] = pd.Series(rows)
        out.append(pd.DataFrame(d))
    return out


def finish(X, L, C, classes):
    X = pd.DataFrame(X).sort_index(); idx = X.index
    L = pd.DataFrame({a: (L[a].reindex(idx) if isinstance(L[a], pd.Series) else pd.Series(np.nan, idx)) for a in X})
    C = pd.DataFrame({a: (C[a].reindex(idx) if isinstance(C[a], pd.Series) else pd.Series(np.nan, idx)) for a in X})
    return X, L, C, classes
