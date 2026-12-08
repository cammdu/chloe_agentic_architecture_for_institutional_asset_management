import numpy as np
import pandas as pd

from taa_inputs import decision as dc, volatility as vm


def test_tilt_only_derisks_and_respects_cap():
    assert vm.equity_tilt(0.10, 0.15, 0.6, 0.15) == 0.0
    assert abs(vm.equity_tilt(0.20, 0.15, 0.6, 0.15) - (-0.15)) < 1e-12      # 0.6 * 0.25 = 0.15
    assert vm.equity_tilt(0.60, 0.15, 0.6, 0.15) == -0.15


def test_realised_vol_annualises():
    idx = pd.bdate_range("2000-01-03", "2000-03-31")
    s = pd.Series(0.01, index=idx)
    assert np.allclose(vm.realised_vol(s).to_numpy(), 0.01 * np.sqrt(252))


def test_decide_full_investment_and_te():
    cfg = dc.load_config(); saa = np.array([0.6, 0.4, 0.0])
    o = vm.decide(saa.copy(), saa, -0.15, np.diag([0.0036, 0.0004, 0.0]), cfg, np.array([0.001, 0.0005, 0]))
    assert abs(o["new_holdings"].sum() - 1) < 1e-12 and o["tracking_error"] <= 0.03 + 1e-12 and o["new_holdings"][2] > 0
