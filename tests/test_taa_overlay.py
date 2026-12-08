import numpy as np

from taa_inputs import overlay as ov


def test_channel_only_caps_equities_in_recession():
    w = ov.regime_channel(np.array([0.6, 0.6, 0.3]), np.array([0.2, 0.7, 0.9]))
    assert w.tolist() == [0.6, 0.3, 0.3]


def test_static_portfolio_has_no_costs_after_the_first_month():
    n = 24; r = np.full(n, 0.01)
    res = ov.backtest(np.full(n, 0.6), np.ones(n), r, r, np.zeros(n))
    assert res["turnover per year"] == 0.0 and abs(res["ann return"] - (1.01 ** 12 - 1)) < 1e-9
