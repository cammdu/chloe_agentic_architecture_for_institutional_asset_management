import numpy as np
import pandas as pd

from taa_inputs import decision_multi as dm, relative_signals as rs


def test_signals_skip_the_latest_month():
    idx = pd.date_range("2000-01-31", periods=80, freq="ME")
    x = pd.DataFrame({"a": 0.0, "b": 0.0}, index=idx); x.iloc[-1, 0] = 0.5     # a jump in the last month only
    assert rs.momentum(x).iloc[-1].tolist() == [0.0, 0.0]


def test_composite_is_class_neutral():
    idx = pd.date_range("2000-01-31", periods=3, freq="ME")
    S = pd.DataFrame({"e1": [1, 2, 3], "e2": [0, 0, 0], "b1": [5, 1, 0], "b2": [1, 1, 1], "b3": [0, 2, 9]}, index=idx, dtype=float)
    cl = {"e1": "eq", "e2": "eq", "b1": "bd", "b2": "bd", "b3": "bd"}
    C = rs.composite({"momentum": S, "value": S, "carry": S}, cl)
    assert np.allclose(C[["e1", "e2"]].sum(axis=1), 0) and np.allclose(C[["b1", "b2", "b3"]].sum(axis=1), 0)


def test_decision_keeps_class_weights_and_limits():
    cfg = dm.load_config(); cl = ["eq", "eq", "bd", "bd"]
    saa = np.array([0.3, 0.3, 0.2, 0.2])
    o = dm.decide(saa.copy(), saa, np.array([3.0, -3.0, 2.0, -2.0]), cl, np.eye(4) * 0.004, np.full(4, 0.001), cfg)
    w = o["new_holdings"]
    assert abs(w[:2].sum() - 0.6) < 1e-12 and abs(w[2:].sum() - 0.4) < 1e-12 and np.all(w >= -1e-12)
    assert o["tracking_error"] <= 0.03 + 1e-12


def test_no_signal_holds():
    cfg = dm.load_config(); saa = np.array([0.5, 0.5])
    o = dm.decide(saa.copy(), saa, np.array([np.nan, np.nan]), ["eq", "eq"], np.eye(2) * 1e-3, np.zeros(2), cfg)
    assert np.allclose(o["trade"], 0)
