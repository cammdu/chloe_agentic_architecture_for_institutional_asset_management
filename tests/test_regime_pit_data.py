"""Point-in-time data layer: values are exactly what was published on each date, never later."""
import pandas as pd
import pytest

from regime_model.catalog import SeriesSpec
from regime_model.pit_data import FAR_FUTURE, RevisionHistory, build_revision_table, build_unrevised_table

SPEC = SeriesSpec("TEST", "cycle", "M", True, 7, "test series", growth=True)


def _raw():
    # January published 2000-02-04 as 100, revised 2000-03-03 to 101.
    # February published 2000-03-03 as 102. First vintage is 2000-02-04, so January
    # in that vintage is a real record; December 1999 also first appears then and
    # therefore gets a pseudo window (period end + 7 days, until the day before).
    return pd.DataFrame({
        "date": ["1999-12-01", "2000-01-01", "2000-01-01", "2000-02-01"],
        "value": ["99", "100", "101", "102"],
        "realtime_start": ["2000-02-04", "2000-02-04", "2000-03-03", "2000-03-03"],
        "realtime_end": ["9999-12-31", "2000-03-02", "9999-12-31", "9999-12-31"],
    })


def test_as_of_returns_only_values_published_by_that_date():
    h = RevisionHistory(SPEC, build_revision_table(_raw(), SPEC))
    feb = h.as_of("2000-02-10")
    assert feb.to_dict() == {pd.Timestamp("1999-12-01"): 99.0, pd.Timestamp("2000-01-01"): 100.0}
    mar = h.as_of("2000-03-03")
    assert mar[pd.Timestamp("2000-01-01")] == 101.0 and mar[pd.Timestamp("2000-02-01")] == 102.0


def test_day_before_release_does_not_see_the_release():
    h = RevisionHistory(SPEC, build_revision_table(_raw(), SPEC))
    assert pd.Timestamp("2000-02-01") not in h.as_of("2000-03-02").index
    assert h.as_of("2000-03-02")[pd.Timestamp("2000-01-01")] == 100.0


def test_pre_vintage_values_are_flagged_pseudo_and_lagged():
    t = build_revision_table(_raw(), SPEC)
    pseudo = t[~t["vintage"]]
    # Dec 1999 was published before the first vintage, so it gets a pseudo window. Jan 2000's
    # typical release (31 Jan + 7 days) falls after the first vintage, so that vintage is its real release.
    assert set(pseudo["date"]) == {pd.Timestamp("1999-12-01")}
    dec = pseudo[pseudo["date"] == pd.Timestamp("1999-12-01")].iloc[0]
    assert dec["realtime_start"] == pd.Timestamp("2000-01-07")      # 31 Dec 1999 + 7 days
    assert dec["realtime_end"] == pd.Timestamp("2000-02-03")        # day before first vintage
    h = RevisionHistory(SPEC, t)
    assert not h.is_vintage_at("2000-01-31") and h.is_vintage_at("2000-02-04")
    assert h.as_of("2000-01-06").empty and h.as_of("2000-01-07").index.tolist() == [pd.Timestamp("1999-12-01")]


def test_unrevised_series_known_from_period_end_plus_lag():
    spec = SeriesSpec("MKT", "driver", "M", False, 0, "market")
    t = build_unrevised_table(pd.Series([1.0, 2.0], index=pd.to_datetime(["2000-01-01", "2000-02-01"])), spec)
    h = RevisionHistory(spec, t)
    assert h.as_of("2000-01-30").empty
    assert h.as_of("2000-01-31").tolist() == [1.0]
    assert (t["realtime_end"] == FAR_FUTURE).all()


@pytest.mark.parametrize("d", ["2000-02-03", "2000-02-04", "2000-03-02", "2000-03-03", "2001-01-01"])
def test_changing_later_releases_never_changes_earlier_views(d):
    """Look-ahead test: perturb every row published after d; the view at d must not move."""
    raw = _raw()
    base = RevisionHistory(SPEC, build_revision_table(raw, SPEC)).as_of(d)
    t = build_revision_table(raw, SPEC)
    t.loc[t["realtime_start"] > pd.Timestamp(d), "value"] += 1000
    assert RevisionHistory(SPEC, t).as_of(d).equals(base)
