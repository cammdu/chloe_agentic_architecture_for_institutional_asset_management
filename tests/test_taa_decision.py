import numpy as np

from taa_inputs import decision as dc


def _cfg():
    return dc.load_config()


def test_no_signal_holds_the_saa():
    cfg = _cfg(); saa = np.array([0.6, 0.4, 0.0])
    out = dc.decide(saa.copy(), saa, 0.0, 0.0, np.eye(3) * 1e-3, cfg)
    assert out["trade"] == [0.0, 0.0, 0.0] and out["reasons"] == ["inside the no-trade band: hold"]


def test_tilt_respects_caps_and_full_investment():
    cfg = _cfg(); saa = np.array([0.6, 0.4, 0.0])
    out = dc.decide(saa.copy(), saa, -1.0, -1.0, np.eye(3) * 1e-2, cfg)
    a = np.array(out["active_vs_saa"])
    assert abs(sum(out["new_holdings"]) - 1) < 1e-9 and np.all(np.abs(a) <= 0.15 + 1e-9)
    assert out["tracking_error"] <= 0.03 + 1e-9
