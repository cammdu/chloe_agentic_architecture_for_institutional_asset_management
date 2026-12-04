"""Answer keys: turning-point dating, phase labels, inflation persistence rule, label availability."""
import numpy as np
import pandas as pd

from regime_model import answer_keys as ak


def _sine(months=240, period=60):
    idx = pd.date_range("1980-01-31", periods=months, freq="ME")
    return pd.Series(np.sin(2 * np.pi * np.arange(months) / period), index=idx)


def test_bry_boschan_finds_every_peak_and_trough_of_a_clean_cycle():
    x = _sine()
    turns = ak.bry_boschan(x)
    kinds = [t.kind for t in turns]
    assert kinds == ["P", "T"] * (len(kinds) // 2) or kinds == ["P", "T"] * (len(kinds) // 2) + ["P"]
    peaks = [t.date for t in turns if t.kind == "P"]
    # sin peaks at months 15, 75, 135, 195
    assert [x.index.get_loc(p) for p in peaks] == [15, 75, 135, 195]


def test_bry_boschan_drops_short_wiggles():
    x = _sine()
    x.iloc[100:103] += [0.0, 0.3, 0.0]      # a 2-month blip on the way down
    turns = ak.bry_boschan(x)
    assert all(abs(x.index.get_loc(t.date) - 101) > 2 for t in turns)


def test_downturn_runs_from_month_after_peak_to_trough():
    x = _sine()
    turns = ak.bry_boschan(x)
    d = ak.downturn_indicator(x, turns)
    assert d.iloc[15] == 0 and d.iloc[16] == 1 and d.iloc[45] == 1 and d.iloc[46] == 0


def test_cycle_key_nber_overrides_and_gap_sign_splits_upswing():
    q = pd.date_range("1980-01-01", periods=60, freq="QS")
    gap = np.sin(2 * np.pi * np.arange(60) / 20)                       # 5-year cycle in %
    gdp = pd.Series(100 * (1 + gap / 100), index=q)
    pot = pd.Series(100.0, index=q)
    usrec = pd.Series(0, index=pd.date_range("1980-01-01", periods=180, freq="MS"))
    usrec.iloc[40:46] = 1
    key = ak.cycle_key(gdp, pot, usrec)
    assert (key.loc[key["nber"] == 1, "phase"] == "Recession").all()
    up = key[(key["nber"] == 0) & (key["downturn"] == 0)]
    assert (up.loc[up["gap"] < 0, "phase"] == "Recovery").all()
    assert (up.loc[up["gap"] >= 0, "phase"] == "Expansion").all()
    assert set(key["phase"]) <= set(ak.PHASES)


def test_inflation_key_needs_six_months_and_backdates_the_switch():
    idx = pd.date_range("2000-01-31", periods=24, freq="ME")
    pi = pd.Series(1.5, index=idx)
    pi.iloc[5:8] = 2.5          # 3-month blip: not a switch
    pi.iloc[12:] = 2.5          # sustained from month 12
    s = ak.inflation_key(pi)
    assert s.iloc[:12].eq(0).all()
    assert s.iloc[12:].eq(1).all()
    assert ak.switches(s).to_dict() == {idx[12]: 1}


def test_labels_only_usable_after_24_months():
    months = pd.date_range("2000-01-31", periods=36, freq="ME")
    mask = ak.label_known_by(months, pd.Timestamp("2002-06-30"))
    assert months[mask].max() == pd.Timestamp("2000-06-30")
