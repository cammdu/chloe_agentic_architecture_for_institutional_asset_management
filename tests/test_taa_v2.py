import numpy as np

from taa_inputs import vol_trend_v2 as v2


def test_scales_continuous_and_derisk_only():
    s = v2.scales(np.array([0.10, 0.20, 0.40]), np.array([0.15, 0.15, 0.15]), np.array([0.1, 0.1, -0.1]))
    assert np.allclose(s, [1.0, 0.75, 0.375 * 0.5])


def test_decide_moves_cut_to_cash_and_respects_limits():
    cfg = v2.load_config(); saa = np.array([0.3, 0.3, 0.2, 0.2, 0.0])
    o = v2.decide(saa.copy(), saa, np.array([0.5, 1, 1, 0.5]), np.diag([0.004, 0.004, 0.0004, 0.0004, 0]), np.full(5, 0.001), cfg)
    w = o["new_holdings"]
    assert abs(w.sum() - 1) < 1e-12 and w[-1] > 0 and np.all(w[:-1] <= saa[:-1] + 1e-12) and o["tracking_error"] <= 0.03 + 1e-12


def test_blend_scales():
    s = v2.scales_blend(np.array([0.1, -0.1, 0.1, -0.1, np.nan]), np.array([0.1, 0.1, -0.1, -0.1, -0.1]))
    assert np.allclose(s, [1.0, 0.75, 0.75, 0.5, 0.75])
