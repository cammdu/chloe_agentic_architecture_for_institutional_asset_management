"""Polya-Gamma draws and the hierarchical switch-odds sampler."""
import numpy as np
import pandas as pd
from scipy.special import expit

from regime_model.inflation_switches import fit_switch_model, standardised_momentum, split_rhat
from regime_model.polya_gamma import pg1


def test_polya_gamma_matches_known_mean_and_variance():
    rng = np.random.default_rng(7)
    for c in (0.0, 1.0, 4.0):
        x = pg1(np.full(100_000, c), rng)
        mean = 0.25 if c == 0 else np.tanh(c / 2) / (2 * c)
        var = 1 / 24 if c == 0 else (np.sinh(c) - c) / (4 * c ** 3 * np.cosh(c / 2) ** 2)
        assert abs(x.mean() - mean) < 0.005 and abs(x.var() - var) / var < 0.05


def test_momentum_uses_only_past_months_for_its_scale():
    pi = pd.Series(np.sin(np.arange(200) / 7.0), index=pd.date_range("1990-01-31", periods=200, freq="ME"))
    z = standardised_momentum(pi)
    later = pi.copy()
    later.iloc[150:] += 50.0                     # a huge change after month 149
    assert np.allclose(z.iloc[:150].dropna(), standardised_momentum(later).iloc[:150].dropna())


def _synthetic_rows(seed=0):
    """7 countries, true alpha = -4, true beta = 1.5, no year effects."""
    rng = np.random.default_rng(seed)
    n = 3000
    x = np.maximum(0, rng.standard_normal(n * 7))
    y = (rng.uniform(size=x.size) < expit(-4 + 1.5 * x)).astype(int)
    return pd.DataFrame({"country": np.repeat(list("ABCDEFG"), n), "year": np.tile(np.arange(2000, 2030), n * 7 // 30),
                         "x": x, "y": y})


def test_sampler_recovers_known_parameters_and_is_reproducible():
    rows = _synthetic_rows()
    a = fit_switch_model(rows, "up", seed=3, n_iter=1500, burn=500, thin=5)
    b = fit_switch_model(rows, "up", seed=3, n_iter=1500, burn=500, thin=5)
    assert np.array_equal(a.draws["beta"], b.draws["beta"])          # same seed, same draws
    assert abs(a.draws["mu_a"].mean() + 4.0) < 0.4
    assert abs(a.draws["beta"].mean() - 1.5) < 0.4
    c = fit_switch_model(rows, "up", seed=4, n_iter=1500, burn=500, thin=5)
    assert split_rhat([a.draws["mu_a"], c.draws["mu_a"]]) < 1.1
