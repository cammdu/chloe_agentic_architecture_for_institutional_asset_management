"""Tests for agent_regime_elimination (synthetic data only: no network, no API calls)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agent_regime_elimination as m  # noqa: E402


def _monthly_index(start="1958-01-01", end="2005-12-01"):
    return pd.date_range(start, end, freq="MS")


def _synthetic_raw(seed=0):
    """FRED-shaped raw series with a business cycle: recessions every ~8 years, indicators that follow it."""
    rng = np.random.default_rng(seed)
    idx = _monthly_index()
    n = len(idx)
    phase = 2 * np.pi * np.arange(n) / 96.0
    cycle = np.sin(phase)                                    # +1 boom, -1 bust
    usrec = (cycle < -0.85).astype(float)
    q = pd.date_range(idx[0], idx[-1], freq="QS")
    qpos = np.searchsorted(idx, q)
    potential = 1000 * 1.0075 ** np.arange(len(q))
    gdp = potential * (1 + 0.02 * np.sin(2 * np.pi * qpos / 96.0 - 0.6))
    unrate = 5.5 - 1.5 * cycle + rng.normal(0, 0.05, n)
    weekly = pd.date_range(idx[0], idx[-1], freq="W-SAT")
    wcycle = np.interp(weekly.values.astype("int64"), idx.values.astype("int64"), cycle)
    s = lambda values, index=idx: pd.Series(values, index=index)  # noqa: E731
    return {
        "USREC": s(usrec),
        "GDPC1": s(gdp, q),
        "GDPPOT": s(potential, q),
        "NROU": s(np.full(len(q), 5.5), q),
        "UNRATE": s(unrate),
        "PAYEMS": s(100000 * np.exp(np.cumsum(0.0015 + 0.002 * cycle + rng.normal(0, 0.0005, n)))),
        "SAHMREALTIME": s(np.clip(-0.6 * cycle, -0.3, None) + rng.normal(0, 0.03, n)),
        "ICSA": s(350000 * np.exp(-0.25 * wcycle + rng.normal(0, 0.02, len(weekly))), weekly),
        "CFNAIMA3": s(0.6 * cycle + rng.normal(0, 0.1, n)),
        "GACDFSA066MSFRBPHI": s(15 * cycle + rng.normal(0, 3, n)),
        "TCU": s(80 + 4 * cycle + rng.normal(0, 0.3, n)),
        "NFCI": s(-0.5 * cycle + rng.normal(0, 0.05, n)),
        "BAA": s(7.5 - 0.8 * cycle + rng.normal(0, 0.05, n)),
        "GS10": s(6 + rng.normal(0, 0.05, n)),
        "TB3MS": s(5 + 1.0 * cycle + rng.normal(0, 0.05, n)),
        "PCEPILFE": s(100 * np.exp(np.cumsum(0.0025 + 0.0005 * cycle))),
    }


# --------------------------------------------------------------------------- labels

def test_labels_follow_output_gap_and_nber():
    raw = _synthetic_raw()
    lab = m.build_regime_labels(raw["USREC"], raw["GDPC1"], raw["GDPPOT"], min_duration=1)
    assert set(lab.unique()) <= set(m.REGIMES)
    rec = raw["USREC"].copy()
    rec.index = rec.index + pd.offsets.MonthEnd(0)
    rec = rec.reindex(lab.index)
    assert (lab[rec == 1] == "Recession").all()
    assert not (lab[rec == 0] == "Recession").any()


def test_short_runs_merge_but_never_into_recession():
    idx = pd.date_range("2000-01-31", periods=14, freq="ME")
    lab = pd.Series(["Recession"] * 4 + ["Recovery"] * 2 + ["Expansion"] * 8, index=idx, dtype=object)
    out = m._merge_short_runs(lab, min_duration=6)
    assert (out.iloc[:4] == "Recession").all()                 # recession untouched
    assert (out.iloc[4:6] == "Expansion").all()                # short run joins the non-recession run after it
    lab2 = pd.Series(["Expansion"] * 8 + ["Late-cycle"] * 2 + ["Expansion"] * 8, index=pd.date_range(
        "2000-01-31", periods=18, freq="ME"), dtype=object)
    assert (m._merge_short_runs(lab2, 6) == "Expansion").all()


# --------------------------------------------------------------------------- change-size confidence

def test_change_confidence_is_a_percentile():
    past = np.arange(1, 101, dtype=float) / 100   # moves of 0.01 .. 1.00
    assert m.change_confidence(0.005, past) == 0.0
    assert m.change_confidence(2.0, past) == 1.0
    assert m.change_confidence(0.505, past) == pytest.approx(0.5)


def test_small_move_across_threshold_barely_moves_confirmed_level():
    rng = np.random.default_rng(1)
    idx = pd.date_range("1990-01-31", periods=120, freq="ME")
    x = pd.Series(1.99 + rng.normal(0, 0.3, 120), index=idx)
    x.iloc[-2] = 1.99
    x.iloc[-1] = 2.00
    eff, conf = m.confirmed_levels(x, window=3, min_history=36)
    assert conf.iloc[-1] < 0.1
    big = x.copy()
    big.iloc[-1] = 4.0
    eff_big, conf_big = m.confirmed_levels(big, window=3, min_history=36)
    assert conf_big.iloc[-1] > 0.9
    assert eff_big.iloc[-1] > eff.iloc[-1] + 1.5


def test_confirmed_levels_have_no_look_ahead():
    rng = np.random.default_rng(2)
    idx = pd.date_range("1990-01-31", periods=100, freq="ME")
    x = pd.Series(rng.normal(0, 1, 100), index=idx)
    eff1, _ = m.confirmed_levels(x, 3)
    y = x.copy()
    y.iloc[80:] += 50
    eff2, _ = m.confirmed_levels(y, 3)
    pd.testing.assert_series_equal(eff1.iloc[:80], eff2.iloc[:80])


# --------------------------------------------------------------------------- data shaping

def test_point_in_time_applies_publication_lags():
    raw = _synthetic_raw()
    panel = m.build_indicator_panel(raw)
    pit = m.point_in_time(panel)
    t = pd.Timestamp("1990-06-30")
    assert pit.at[t, "cfnai_ma3"] == pytest.approx(panel.at[pd.Timestamp("1990-05-31"), "cfnai_ma3"])  # lag 1
    assert pit.at[t, "nfci"] == pytest.approx(panel.at[t, "nfci"])                                      # lag 0
    assert pit.index.max() > panel.index.max()  # the decision month after the last lagged release exists


# --------------------------------------------------------------------------- model

def test_fit_ignores_data_after_cutoff():
    raw = _synthetic_raw()
    p = m.RegimeEliminationParams()
    lab = m.build_regime_labels(raw["USREC"], raw["GDPC1"], raw["GDPPOT"])
    panel = m.point_in_time(m.build_indicator_panel(raw))
    cut = pd.Timestamp("1990-12-31")
    a = m.fit_model(panel, lab, p, through=cut)
    changed = panel.copy()
    changed.loc[cut + pd.offsets.MonthEnd(1):] += 100
    b = m.fit_model(changed, lab, p, through=cut)
    assert a.params == b.params
    np.testing.assert_allclose(a.transition.to_numpy(), b.transition.to_numpy())
    np.testing.assert_allclose(a.transition.sum(axis=1).to_numpy(), 1.0)


def test_filter_step_soft_veto():
    p = m.RegimeEliminationParams(evidence_temperature=1.0)
    transition = pd.DataFrame(np.eye(5) * 0.9 + 0.02, index=m.REGIMES, columns=m.REGIMES)
    transition = transition.div(transition.sum(axis=1), axis=0)
    prior = np.full(5, 0.2)
    ll = pd.DataFrame([[0, 0, 0, -20, 0]], columns=list(m.REGIMES), index=["labour"])
    post = m.filter_step(prior, transition, ll, p)
    assert post.sum() == pytest.approx(1.0)
    assert post[m.REGIMES.index("Recession")] < 0.01               # ruled out ...
    assert post[m.REGIMES.index("Recession")] >= p.probability_floor * 0.99  # ... but never to exactly zero


def test_tilt_strength_is_exponential_in_confidence():
    s = m.tilt_strength(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), k=3)
    assert s[0] == pytest.approx(0) and s[-1] == pytest.approx(1)
    assert np.all(np.diff(s) > 0) and np.all(np.diff(np.diff(s)) > 0)  # rising, and rising faster
    assert s[2] < 0.5


def test_end_to_end_on_synthetic_cycle():
    raw = _synthetic_raw()
    res = m.run_regime_elimination(raw, eval_start="1975-01-31")
    state = res["state"]
    assert sum(state["regime_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert set(state["survivors"]) | set(state["ruled_out"]) == set(m.REGIMES)
    ev = res["evaluation"]
    assert ev["mean_prob_on_true_regime"] > 0.2   # better than a uniform guess on a clean cycle
    assert isinstance(state["revision_noise"], str)


# --------------------------------------------------------------------------- revision noise

def test_first_release_parsing_and_revision_noise():
    content = json.dumps({"observations": [
        {"realtime_start": "2000-02-04", "realtime_end": "2000-03-02", "date": "2000-01-01", "value": "100"},
        {"realtime_start": "2000-03-03", "realtime_end": "2000-04-06", "date": "2000-02-01", "value": "."},
    ]}).encode()
    s = m.parse_fred_first_release_json(content, "PAYEMS")
    assert list(s.values) == [100.0] and s.index[0] == pd.Timestamp("2000-01-01")

    raw = _synthetic_raw()
    first = {"PAYEMS": raw["PAYEMS"] * (1 + np.random.default_rng(3).normal(0, 0.001, len(raw["PAYEMS"])))}
    noise = m.estimate_revision_noise(raw, first)
    assert set(noise) == {"payrolls_3m_ann"}
    assert noise["payrolls_3m_ann"] > 0

    calls = []

    def fake_get(url, params):
        calls.append(params)
        return content

    out = m.download_first_releases("KEY", ["PAYEMS"], get=fake_get)
    assert calls[0]["output_type"] == "4" and calls[0]["api_key"] == "KEY"
    assert len(out["PAYEMS"]) == 1


# --------------------------------------------------------------------------- published labels and recession vote

def test_published_labels_use_nber_then_oecd_direction_then_gap_level():
    raw = _synthetic_raw()
    idx = raw["USREC"].index
    cycle = np.sin(2 * np.pi * np.arange(len(idx)) / 96.0)
    downturn = pd.Series((np.gradient(cycle) < 0).astype(float), index=idx).loc[:"1999-12-01"]  # stops early, like OECD
    lab = m.build_regime_labels_published(raw["USREC"], downturn, raw["GDPC1"], raw["GDPPOT"], min_duration=1)
    rec = m._monthly(raw["USREC"]).reindex(lab.index)
    assert (lab[rec == 1] == "Recession").all()
    down = m._monthly(downturn).reindex(lab.index)
    assert lab[(down == 1) & (rec != 1)].isin(["Late-cycle", "Slowdown"]).all()
    assert lab[(down == 0) & (rec != 1)].isin(["Expansion", "Recovery"]).all()
    # after the OECD series ends the labels fall back to the output-gap direction labels
    fallback = m.build_regime_labels(raw["USREC"], raw["GDPC1"], raw["GDPPOT"], min_duration=1)
    after = lab.index[lab.index > m._monthly(downturn).index.max()]
    assert len(after) and (lab[after] == fallback.reindex(after)).all()


def test_recession_vote_counts_published_rules_with_lags():
    idx = pd.date_range("2000-01-01", periods=6, freq="MS")
    raw = {
        "CFNAIMA3": pd.Series([0, -1, -1, 0, 0, 0], index=idx, dtype=float),
        "SAHMREALTIME": pd.Series([0, 0, 0.6, 0.6, 0, 0], index=idx, dtype=float),
        "RECPROUSM156N": pd.Series([0, 90, 90, 0, 0, 0], index=idx, dtype=float),
    }
    v = m.recession_vote_count(raw)
    # CFNAI and Sahm are read 1 month later, Chauvet-Piger 2 months later
    assert np.isnan(v.loc["2000-01-31"])          # nothing published yet
    assert list(v.loc["2000-02-29":].values) == [0.0, 1.0, 3.0, 2.0, 0.0]


def test_vote_family_is_a_soft_veto_and_can_be_switched_off():
    raw = _synthetic_raw()
    on = m.run_regime_elimination(raw, m.RegimeEliminationParams(vote_uniform_mix=0.25), eval_start="1975-01-31")
    assert on["model"].vote_probs is not None
    assert (on["model"].vote_probs.to_numpy() >= 0.25 / 4 - 1e-12).all()
    assert "recession_vote" in on["state"]
    off = m.run_regime_elimination(raw, m.RegimeEliminationParams(use_recession_vote=False), eval_start="1975-01-31")
    assert off["model"].vote_probs is None and "recession_vote" not in off["state"]


def test_indicator_set_drops_market_indicators_and_restores():
    import agent_regime_elimination as ae
    full = ae.INDICATORS
    with ae.indicator_set(ae.MARKET_INDICATORS) as used:
        names = {i.name for i in ae.INDICATORS}
        assert names == {i.name for i in used} and not names & set(ae.MARKET_INDICATORS)
        assert len(ae.INDICATORS) == len(full) - 3 and set(ae.INDICATOR_BY_NAME) == names
    assert ae.INDICATORS is full and len(ae.INDICATOR_BY_NAME) == len(full)
