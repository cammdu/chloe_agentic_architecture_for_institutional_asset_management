"""Point-in-time data: each value exactly as it could have been downloaded on a decision date.

ALFRED keeps every published version of a revised FRED series. One download
with realtime_start=1776-07-04 and realtime_end=9999-12-31 returns the full
revision history: one row per (observation date, value) with the window of
calendar days during which that value was the published one.

    as_of(series, d)  ->  for each observation date, the value whose window contains d

Before a series' first ALFRED vintage there is no record of what was
published, so the earliest vintage's values are used, released after the
series' typical lag, and flagged as pseudo real-time (vintage=False). The
model widens the likelihood of flagged values by their revision noise.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .catalog import BY_ID, SeriesSpec

logger = logging.getLogger(__name__)

FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_VINTAGES_URL = "https://api.stlouisfed.org/fred/series/vintagedates"
REALTIME_MIN = "1776-07-04"
REALTIME_MAX = "9999-12-31"
PAGE = 100_000
FAR_FUTURE = pd.Timestamp("2262-04-01")   # pandas' timestamp ceiling stands in for 9999-12-31


# -----------------------------------------------------------------------------
# Revision history table
# -----------------------------------------------------------------------------

def _period_end(dates: pd.Series, freq: str) -> pd.Series:
    """FRED dates a period by its first day; the period ends at month / quarter / week end."""
    if freq == "M":
        return dates + pd.offsets.MonthEnd(0)
    if freq == "Q":
        return dates + pd.offsets.QuarterEnd(0)
    if freq == "W":
        return dates            # FRED weekly dates are already the week-ending date
    return dates


@dataclass
class RevisionHistory:
    """All published versions of one series.

    table columns: date (observation period start), value, realtime_start,
    realtime_end (inclusive), vintage (True if from a real ALFRED record).
    """
    spec: SeriesSpec
    table: pd.DataFrame

    @property
    def first_vintage(self) -> pd.Timestamp:
        real = self.table.loc[self.table["vintage"], "realtime_start"]
        return real.min() if len(real) else FAR_FUTURE

    def as_of(self, decision_date: pd.Timestamp | str) -> pd.Series:
        """Values known on decision_date, indexed by observation date. Never includes later releases."""
        # For each observation: the most recent value published on or before d, i.e. the row with the
        # largest realtime_start <= d. realtime_end is not needed: a later publication always supersedes,
        # and ALFRED sometimes leaves a gap of a few days during comprehensive revisions (Dec 2003 NIPA),
        # when a reader still had the previously published value.
        d = pd.Timestamp(decision_date)
        t = self.table
        live = t[t["realtime_start"] <= d].sort_values(["date", "realtime_start"])
        out = live.drop_duplicates("date", keep="last").set_index("date")["value"].sort_index()
        out.name = self.spec.fred_id
        return out

    def is_vintage_at(self, decision_date: pd.Timestamp | str) -> bool:
        """True if values known at decision_date come from a real ALFRED record, not pseudo real-time."""
        return pd.Timestamp(decision_date) >= self.first_vintage

    def first_release(self) -> pd.Series:
        """The first published value of each observation (what a real-time reader first saw)."""
        t = self.table.sort_values(["date", "realtime_start"])
        return t.drop_duplicates("date", keep="first").set_index("date")["value"]

    def release_dates(self) -> pd.Series:
        """Date each observation was first published."""
        t = self.table.sort_values(["date", "realtime_start"])
        return t.drop_duplicates("date", keep="first").set_index("date")["realtime_start"]


def build_revision_table(raw: pd.DataFrame, spec: SeriesSpec) -> pd.DataFrame:
    """Turn ALFRED rows (date, value, realtime_start, realtime_end) into a revision table.

    Observations whose first ALFRED record starts on the series' first vintage
    date were published earlier than that; their true release date is unknown,
    so they get a pseudo window starting at period end + typical lag and
    ending the day before the first vintage, carrying the earliest known value.
    """
    t = raw.copy()
    t["date"] = pd.to_datetime(t["date"])
    t["value"] = pd.to_numeric(t["value"], errors="coerce")
    t["realtime_start"] = pd.to_datetime(t["realtime_start"])
    end = t["realtime_end"].astype(str).replace(REALTIME_MAX, None)
    t["realtime_end"] = pd.to_datetime(end).fillna(FAR_FUTURE)
    t = t.dropna(subset=["value"])
    t["vintage"] = True
    if t.empty:
        return t
    first_vintage = t["realtime_start"].min()
    firsts = t.sort_values("realtime_start").drop_duplicates("date", keep="first")
    backfill = firsts[firsts["realtime_start"] == first_vintage].copy()
    if not backfill.empty:
        release = _period_end(backfill["date"], spec.freq) + pd.Timedelta(days=spec.lag_days)
        backfill["realtime_start"] = release
        backfill["realtime_end"] = first_vintage - pd.Timedelta(days=1)
        backfill["vintage"] = False
        backfill = backfill[backfill["realtime_start"] <= backfill["realtime_end"]]
        t = pd.concat([backfill, t], ignore_index=True)
    return t.sort_values(["date", "realtime_start"]).reset_index(drop=True)


def build_unrevised_table(latest: pd.Series, spec: SeriesSpec) -> pd.DataFrame:
    """An unrevised series (market data): each value is known from period end + lag, forever."""
    dates = pd.to_datetime(pd.Series(latest.index))
    start = _period_end(dates, spec.freq) + pd.Timedelta(days=spec.lag_days)
    return pd.DataFrame({
        "date": dates.values, "value": latest.values,
        "realtime_start": start.values, "realtime_end": FAR_FUTURE, "vintage": True,
    })


# -----------------------------------------------------------------------------
# Downloader with a local parquet cache
# -----------------------------------------------------------------------------

class PointInTimeStore:
    """Downloads and caches revision histories. Needs the free FRED API key in FRED_API_KEY."""

    def __init__(self, cache_dir: str | Path = "data/regime_model/pit",
                 get: Optional[Callable[[str, Dict[str, str]], bytes]] = None,
                 api_key: Optional[str] = None, max_age_days: float = 7.0) -> None:
        self.cache_dir = Path(cache_dir)
        self.api_key = api_key or os.environ.get("FRED_API_KEY")
        self.max_age = max_age_days * 86400
        self._get = get or self._requests_get
        self._mem: Dict[str, RevisionHistory] = {}

    @staticmethod
    def _requests_get(url: str, params: Dict[str, str]) -> bytes:
        import requests
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=(15, 180))
                if r.ok:
                    return r.content
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"FRED request failed with HTTP {r.status_code} for {params.get('series_id')}")
            except (requests.Timeout, requests.ConnectionError):
                pass
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"FRED request failed after retries for {params.get('series_id')}")

    def _fetch_rows(self, series_id: str, all_vintages: bool, first_release: bool = False) -> pd.DataFrame:
        if not self.api_key:
            raise RuntimeError("FRED_API_KEY is not set; the free key is needed for ALFRED vintages.")
        if first_release:
            # A whole-history first-release query times out on FRED for weekly series revised every
            # week (NFCI), so ask for 5-year blocks of observation dates and stack them.
            blocks = []
            for y0 in range(1945, pd.Timestamp.today().year + 1, 5):
                blocks.append(self._fetch_block(series_id, f"{y0}-01-01", f"{y0 + 4}-12-31"))
            return pd.concat(blocks, ignore_index=True)
        return self._fetch_block(series_id, None, None, all_vintages)

    def _fetch_block(self, series_id: str, obs_start: Optional[str], obs_end: Optional[str],
                     all_vintages: bool = True) -> pd.DataFrame:
        first_release = obs_start is not None
        rows, offset = [], 0
        while True:
            params = {"series_id": series_id, "api_key": self.api_key, "file_type": "json",
                      "limit": str(PAGE), "offset": str(offset)}
            if all_vintages:
                params.update(realtime_start=REALTIME_MIN, realtime_end=REALTIME_MAX)
            if first_release:
                params.update(output_type="4", observation_start=obs_start, observation_end=obs_end)  # initial release only
            payload = json.loads(self._get(FRED_OBS_URL, params))
            obs = payload.get("observations", [])
            rows.extend(obs)
            if len(obs) < PAGE:
                break
            offset += PAGE
        return pd.DataFrame(rows, columns=["date", "value", "realtime_start", "realtime_end"])

    def _fetch_vintage(self, series_id: str, vintage_date: str) -> pd.DataFrame:
        """All observations exactly as published in one vintage."""
        params = {"series_id": series_id, "api_key": self.api_key, "file_type": "json",
                  "realtime_start": vintage_date, "realtime_end": vintage_date, "limit": str(PAGE)}
        obs = json.loads(self._get(FRED_OBS_URL, params)).get("observations", [])
        return pd.DataFrame(obs, columns=["date", "value", "realtime_start", "realtime_end"])

    def history(self, series_id: str) -> RevisionHistory:
        if series_id in self._mem:
            return self._mem[series_id]
        spec = BY_ID[series_id]
        path = self.cache_dir / f"{series_id}.parquet"
        if path.exists() and time.time() - path.stat().st_mtime < self.max_age:
            table = pd.read_parquet(path)
        else:
            if spec.revised and spec.first_release_only:
                # Each value is held at its first print forever: realtime_end -> far future.
                # ALFRED's first-release query only returns observations first published after the
                # first vintage, so the first vintage itself is added for the history before it
                # (those rows become pseudo real-time in build_revision_table).
                raw = self._fetch_rows(series_id, True, first_release=True)
                first_v = raw["realtime_start"].min()
                base = self._fetch_vintage(series_id, first_v)
                raw = pd.concat([base, raw], ignore_index=True).drop_duplicates(["date", "realtime_start"])
                raw["realtime_end"] = REALTIME_MAX
                table = build_revision_table(raw, spec)
            elif spec.revised:
                table = build_revision_table(self._fetch_rows(series_id, True), spec)
            else:
                raw = self._fetch_rows(series_id, False)
                latest = pd.Series(pd.to_numeric(raw["value"], errors="coerce").values,
                                   index=pd.to_datetime(raw["date"])).dropna()
                table = build_unrevised_table(latest, spec)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, index=False)
        h = RevisionHistory(spec, table)
        self._mem[series_id] = h
        return h

    def as_of(self, series_id: str, decision_date) -> pd.Series:
        return self.history(series_id).as_of(decision_date)


# -----------------------------------------------------------------------------
# Coverage report: how far back each series is truly real time
# -----------------------------------------------------------------------------

def first_print_changes(h: RevisionHistory) -> pd.Series:
    """% change of each observation vs the previous one, both as of the date the observation was first published:
       chg_t = 100 * (v_t / v_{t-1} - 1), with v read from as_of(release_date_t)."""
    rel = h.release_dates()
    out = {}
    for r, dates in rel.groupby(rel).groups.items():
        view = h.as_of(r)
        prev = view.shift(1)
        for d in dates:
            if d in view.index and pd.notna(prev.get(d)) and prev[d] != 0:
                out[d] = 100.0 * (view[d] / prev[d] - 1.0)
    return pd.Series(out).sort_index()


def coverage_report(store: PointInTimeStore, series_ids: Iterable[str]) -> pd.DataFrame:
    out = []
    for sid in series_ids:
        spec = BY_ID[sid]
        h = store.history(sid)
        t = h.table
        rel = h.release_dates()
        real = rel[rel.index.isin(t.loc[t["vintage"], "date"])]
        lags = (real - _period_end(pd.Series(real.index, index=real.index), spec.freq)).dt.days
        fr, latest = h.first_release(), h.as_of(pd.Timestamp.today())
        common = fr.index.intersection(latest.index)
        if spec.growth:
            # revision of the first-published % change vs today's % change, same observation.
            # The first-print change is taken within the vintage that first printed it,
            # so index re-basings between vintages do not show up as revisions.
            first_chg = first_print_changes(h)
            common = first_chg.index.intersection(latest.index)
            rev = (latest.pct_change(fill_method=None) * 100)[common] - first_chg[common]
        else:
            rev = latest[common] - fr[common]
        out.append({
            "series": sid, "role": spec.role, "freq": spec.freq, "revised": spec.revised,
            "data_from": t["date"].min().date(), "data_to": t["date"].max().date(),
            "real_time_from": (h.first_vintage.date() if spec.revised else t["date"].min().date()),
            "median_release_lag_days": (float(np.median(lags[lags >= 0])) if spec.revised and len(lags) else spec.lag_days),
            "revision_sd": (float(rev.std()) if spec.revised else 0.0),
            "description": spec.description,
        })
    return pd.DataFrame(out)
