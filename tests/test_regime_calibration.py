import numpy as np

from regime_model import calibration as cal


def test_identity_leaves_forecast_unchanged():
    P = np.array([[0.1, 0.2, 0.3, 0.4], [0.7, 0.1, 0.1, 0.1]])
    assert np.allclose(cal.apply(P, cal.IDENTITY), P)


def test_fit_moves_probability_towards_an_under_forecast_phase():
    rng = np.random.default_rng(0)
    P = np.tile([0.4, 0.2, 0.3, 0.1], (2000, 1))
    y = rng.choice(4, size=2000, p=[0.3, 0.35, 0.25, 0.1])   # phase 1 under-forecast, phase 0 over-forecast
    q = cal.apply(P, cal.fit(P, y))[0]
    assert q[1] > 0.3 and q[0] < 0.37 and abs(q.sum() - 1) < 1e-9
