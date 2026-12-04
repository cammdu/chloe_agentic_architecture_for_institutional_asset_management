"""Cycle model: parameter recovery and calibration on data simulated from known parameters."""
import numpy as np
import pandas as pd

from regime_model import cycle_model as cm
from regime_model.answer_keys import PHASES


def _simulate(T=900, seed=0):
    rng = np.random.default_rng(seed)
    mu = np.array([[0.5, 1.0, -0.2], [0.4, -0.5, 0.0], [0.0, -0.8, 0.2], [-1.5, 0.5, 0.6]])
    rho = np.array([0.5, 0.6, 0.3])
    P = np.array([[0.95, 0.04, 0.005, 0.005], [0.003, 0.97, 0.025, 0.002], [0.002, 0.01, 0.96, 0.028], [0.1, 0.002, 0.002, 0.896]])
    S = np.zeros(T, int); E = np.zeros((T, 3)); S[0] = 1; E[0] = mu[1]
    for t in range(1, T):
        S[t] = rng.choice(4, p=P[S[t - 1]])
        E[t] = mu[S[t]] + rho * (E[t - 1] - mu[S[t - 1]]) + 0.4 * rng.standard_normal(3)
    idx = pd.date_range("1950-01-31", periods=T, freq="ME")
    e = pd.DataFrame(E, index=idx, columns=["f", "gap_u", "dgap_u"])
    x = pd.DataFrame(rng.standard_normal((T, 3)), index=idx, columns=["curve", "spread", "nfci"])
    lab = pd.Series([PHASES[s] for s in S], index=idx)
    return e, x, lab, mu, rho


def test_cycle_model_recovers_means_and_persistence():
    e, x, lab, mu, rho = _simulate()
    cp = cm.fit_cycle_model(e, x, lab, seed=1, n_iter=400, burn=150, thin=5)
    assert np.abs(cp.mu.mean(0) - mu).max() < 0.35
    assert np.abs(cp.rho.mean(0) - rho).max() < 0.1


def test_cycle_filter_is_informative_and_reproducible():
    e, x, lab, mu, rho = _simulate(seed=2)
    train = lab.iloc[:600]
    cp = cm.fit_cycle_model(e, x, train, seed=1, n_iter=300, burn=100, thin=5)
    fv = pd.Series(0.0, index=e.index)
    hits, lls = [], []
    for k in range(650, 900, 25):
        d = e.index[k]
        res, _ = cm.filter_cycle(e.iloc[:k], fv, x.iloc[:k + 1], cp, d, horizons=(0,), n_draws=10, start=e.index[k - 120])
        p = res[0]
        j = PHASES.index(lab.iloc[k])
        lls.append(-np.log(p[j]))
    clim = lab.iloc[:600].value_counts(normalize=True).reindex(PHASES).fillna(0.002).to_numpy()
    clim_ll = np.mean([-np.log(clim[PHASES.index(lab.iloc[k])]) for k in range(650, 900, 25)])
    assert np.mean(lls) < clim_ll                     # beats climatology on simulated data
    again, _ = cm.filter_cycle(e.iloc[:700], fv, x.iloc[:701], cp, e.index[700], horizons=(0,), n_draws=10)
    once, _ = cm.filter_cycle(e.iloc[:700], fv, x.iloc[:701], cp, e.index[700], horizons=(0,), n_draws=10)
    assert np.array_equal(again[0], once[0])
