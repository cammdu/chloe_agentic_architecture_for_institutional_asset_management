"""Joint cells, falsification, adaptive conformal sets and scores."""
import numpy as np

from regime_model import joint, scoring


def test_joint_probabilities_multiply_and_sum_to_one():
    p = joint.joint_probs(np.array([0.1, 0.6, 0.2, 0.1]), 0.3)
    assert abs(p.sum() - 1) < 1e-12 and p.min() >= joint.FLOOR * 0.99
    assert abs(p[joint.CELLS.index(("Expansion", "High"))] - 0.18) < 0.01


def test_rule_out_lists_cells_below_five_percent():
    p = joint.joint_probs(np.array([0.02, 0.9, 0.06, 0.02]), 0.5)
    out = joint.ruled_out(p)
    assert ("Expansion", "Low") not in out and ("Recovery", "High") in out


def test_conformal_set_is_the_smallest_high_probability_prefix():
    p = np.array([0.5, 0.3, 0.1, 0.05, 0.02, 0.01, 0.01, 0.01])
    assert joint.conformal_set(p, 0.10) == [0, 1, 2]
    assert joint.conformal_set(p, 0.0) == list(range(8))


def test_adaptive_conformal_reaches_target_coverage_on_calibrated_forecasts():
    rng = np.random.default_rng(0)
    T = 4000
    P = rng.dirichlet(np.ones(8) * 0.7, size=T)
    y = np.array([rng.choice(8, p=p) for p in P])
    res = joint.adaptive_conformal(P, y)
    cov = res["covered"].iloc[500:].astype(float).mean()
    assert 0.87 <= cov <= 0.93


def test_scores_on_known_inputs():
    P = np.array([[0.5, 0.5], [0.9, 0.1]])
    y = np.array([0, 1])
    assert abs(scoring.brier(P, y) - (0.5 + 1.62) / 2) < 1e-12
    assert abs(scoring.log_loss(np.array([0.5, 0.1])) - (np.log(2) + np.log(10)) / 2) < 1e-12
    assert scoring.weighted_score({0: 1.0, 1: 2.0, 3: 3.0}) == 0.2 + 1.0 + 0.9


def test_diebold_mariano_detects_a_clearly_better_model():
    rng = np.random.default_rng(1)
    a = rng.normal(1.0, 0.3, 500)
    b = a + 0.2 + rng.normal(0, 0.1, 500)
    r = scoring.diebold_mariano(a, b, h=1)
    assert r["mean_diff"] < 0 and r["p_value"] < 0.001 and r["lags"] >= 1


def test_taa_frame_uses_one_month_ahead_probabilities():
    import pandas as pd
    from regime_model.answer_keys import PHASES
    from regime_model.run import taa_frame
    idx = pd.date_range("2020-01-31", periods=2, freq="ME")
    h = pd.DataFrame({f"p_{p}_h1": [0.1, 0.4] if p == "Recession" else [0.3, 0.2] for p in PHASES}, index=idx)
    f = taa_frame(h)
    assert list(f["regime"]) == ["Recovery", "Recession"]
    assert set(c for c in f.columns if c.startswith("p_")) == {f"p_{p}" for p in PHASES}
