import numpy as np
import pandas as pd

from regime_model import cycle_direct as cd
from regime_model.answer_keys import PHASES


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1970-01-31", periods=n, freq="ME")
    phase_i = (np.arange(n) // 25) % 4                       # persistent phases
    f = np.array([0.5, 1.0, 0.0, -1.5])[phase_i] + 0.3 * rng.standard_normal(n)
    gap_u = np.array([1.0, -0.5, -1.0, 1.5])[phase_i] + 0.3 * rng.standard_normal(n)
    e = pd.DataFrame({"f": f, "gap_u": gap_u}, index=idx)
    e["dgap_u"] = e["gap_u"].diff(3)
    drv = pd.DataFrame(rng.standard_normal((n, 3)), index=idx, columns=["curve", "spread", "nfci"])
    return e.dropna(), drv, pd.Series([PHASES[i] for i in phase_i], index=idx)


def test_direct_model_beats_uniform_and_is_deterministic():
    e, drv, phase = _synthetic()
    X = cd.feature_frame(e, drv)
    p1 = cd.fit_direct(X, phase, seed=1, leads=(0, 1), n_iter=300, burn=100, thin=5)
    p2 = cd.fit_direct(X, phase, seed=1, leads=(0, 1), n_iter=300, burn=100, thin=5)
    assert np.allclose(p1.draws[0], p2.draws[0])
    D = p1.design(X)
    y = phase.reindex(X.index).map(PHASES.index).to_numpy()
    ll = -np.mean([np.log(p1.predict(D[i], 0)[y[i]]) for i in range(len(D))])
    assert ll < np.log(4) - 0.5


def test_forecast_uses_lead_from_last_feature_month():
    e, drv, phase = _synthetic()
    X = cd.feature_frame(e, drv)
    p = cd.fit_direct(X, phase, seed=1, leads=range(0, 5), n_iter=200, burn=50, thin=5)
    month = X.index[-1] + pd.offsets.MonthEnd(1)             # one-month publication gap
    out = cd.forecast(X, p, month, horizons=(0, 1, 3))
    x = p.design(X.iloc[[-1]])[0]
    assert np.allclose(out[0], p.predict(x, 1)) and np.allclose(out[3], p.predict(x, 4))
    assert all(abs(v.sum() - 1) < 1e-9 and v.min() >= cd.FLOOR / (1 + 4 * cd.FLOOR) for v in out.values())


def test_macro_only_variant_ignores_market_inputs():
    e, drv, phase = _synthetic()
    X = cd.feature_frame(e, drv, cd.MACRO_FEATURES)
    assert list(X.columns) == list(cd.MACRO_FEATURES) and not set(cd.MARKET_FEATURES) & set(X.columns)
    p = cd.fit_direct(X, phase, seed=1, leads=(0,), n_iter=200, burn=50, thin=5)
    assert p.features == cd.MACRO_FEATURES and p.draws[0].shape[1] == len(cd.MACRO_FEATURES) + 1
    # changing the market inputs leaves the macro-only forecast unchanged
    drv2 = drv * 10 + 3
    X2 = cd.feature_frame(e, drv2, cd.MACRO_FEATURES)
    assert np.allclose(p.design(X), p.design(X2))
