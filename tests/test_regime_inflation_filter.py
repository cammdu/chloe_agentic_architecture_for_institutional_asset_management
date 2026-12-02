"""US inflation filter: monotone in the level, no double counting of persistent readings."""
import numpy as np
import pandas as pd

from regime_model.inflation_filter import InflationParams, filter_inflation


def _params(M=20):
    return InflationParams(q=np.full(M, 0.01), r=np.full(M, 0.04), a_up=np.full(M, -5.0), b_up=np.full(M, 1.5),
                           a_dn=np.full(M, -5.0), b_dn=np.full(M, 0.5))


def _series(values):
    return pd.Series(values, index=pd.date_range("1990-01-31", periods=len(values), freq="ME"))


def test_higher_inflation_means_higher_probability_of_high():
    d = pd.Timestamp("2000-05-31")
    lo = filter_inflation(_series(np.r_[np.full(100, 1.5), np.full(24, 1.9)]), _params(), d)[0]
    hi = filter_inflation(_series(np.r_[np.full(100, 1.5), np.full(24, 2.6)]), _params(), d)[0]
    assert lo < 0.5 < hi


def test_persistent_reading_is_counted_once_not_every_month():
    """Kalman Bayes factors telescope: holding x at 2.05 for 60 months gives about the same
    probability as the Kalman level alone, not a probability driven to certainty."""
    d = pd.Timestamp("2000-05-31")
    x = _series(np.r_[np.full(64, 2.05)])
    p = filter_inflation(x, _params(), d, horizons=(0,))[0]
    assert 0.2 < p < 0.98


def test_forecast_horizons_drift_with_the_switch_odds():
    d = pd.Timestamp("2000-05-31")
    x = _series(np.r_[np.full(100, 1.5), np.linspace(1.5, 1.95, 24)])   # rising fast, still below 2%
    out = filter_inflation(x, _params(), d, horizons=(0, 1, 3))
    assert out[0] <= out[1] <= out[3]
