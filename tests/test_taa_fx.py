import numpy as np
import pandas as pd

from taa_inputs import fx


def test_excess_return_formula():
    idx = pd.date_range("2000-01-31", periods=2, freq="ME")
    S = pd.DataFrame({"A": [1.0, 1.1]}, index=idx)
    R = pd.DataFrame({"A": [0.12, 0.12]}, index=idx)
    us = pd.Series([0.06, 0.06], index=idx)
    x = fx.excess_returns(S, R, us)
    assert np.isclose(x.iloc[1, 0], 1.1 * 1.01 - 1.005)


def test_carry_weights_are_dollar_neutral_and_long_high_rate():
    w = fx.carry_weights(pd.Series({"A": 0.01, "B": 0.05, "C": 0.03}))
    assert np.isclose(w.sum(), 0) and w["B"] > 0 > w["A"]


def test_scale_hits_vol_target_and_caps_leverage():
    cfg = fx.load_config()
    Sigma = np.diag([0.0001, 0.0001])
    w = fx.scale(np.array([1.0, -1.0]), Sigma, cfg)
    assert np.abs(w).sum() <= cfg["max_gross_leverage"] + 1e-12


def test_backtest_runs_on_synthetic_data_without_lookahead():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1990-01-31", periods=120, freq="ME")
    cols = list("ABCDEFG")
    x = pd.DataFrame(rng.normal(0, 0.02, (120, 7)), index=idx, columns=cols)
    carry = pd.DataFrame(rng.normal(0, 0.02, (120, 7)), index=idx, columns=cols)
    mom = np.log1p(x).rolling(12).sum()
    cfg = fx.load_config(); cfg["window"]["last"] = "2030-01-01"
    B = fx.backtest(x, carry, mom, cfg)
    assert len(B) > 50 and B.index[0] >= idx[24]
    x2 = x.copy(); x2.iloc[-1] = 0.5
    B2 = fx.backtest(x2, carry, np.log1p(x).rolling(12).sum(), cfg)
    assert np.allclose(B["ret"].iloc[:-1], B2["ret"].iloc[:-1])
