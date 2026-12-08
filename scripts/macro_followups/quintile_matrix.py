"""Quintile matrix for every cross, signal and horizon (heat-map data).
For each family x signal x cross x horizon: the h-month cross return (window as in the predictive study) by signal quintile,
as excess over the whole-sample mean and median. Full sample: quintiles of the pair sample 1992-2026.
Real time (2002 on): quintile cut-offs from the signal's own history to each date (min 60 obs), excess vs the 2002+ mean/median.
Q5-Q1 spread with a Newey-West t (lags h+1). Not pre-registered: descriptive follow-up."""
import os, sys, json, numpy as np, pandas as pd
from itertools import combinations
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
R = m.assets(); I = m.industries(); V = m.variables()
idx = pd.date_range(m.T0, m.T1, freq='ME')
averaged = {k for k, v in m.CFG['assets'].items() if v.get('averaged')}
VARS = ['infl_level', 'infl_dir', 'p_rec', 'dvix']; HS = [1, 3, 6, 12]

def nwt(y, d, lags):
    X = np.c_[np.ones(len(y)), d]; b = np.linalg.lstsq(X, y, rcond=None)[0]; u = y - X @ b
    se = m.nw_se(u, X, lags); return b[1], b[1] / se[1]

# real-time quintile per signal
RT = {}
for v in VARS:
    xs = V[v].dropna(); q = pd.Series(np.nan, index=idx)
    for t in idx[idx >= m.OOS0]:
        hist = xs[xs.index <= t]
        if len(hist) < 60 or t not in xs.index: continue
        q[t] = np.searchsorted(np.quantile(hist.values, [.2, .4, .6, .8]), xs[t], side='right') + 1
    RT[v] = q
X = {v: V[v].reindex(idx) for v in VARS}
r4 = lambda z: None if z is None or not np.isfinite(z) else round(float(z), 5)
rows = []
for fam, (D, names) in {'assets': (R, list(m.CFG['assets'])), 'industries': (I, list(I.columns))}.items():
    for A, B in combinations(names, 2):
        sh = 1 if (A in averaged or B in averaged) else 0
        for h in HS:
            y = m.fwd(D[A], D[B], h, sh).reindex(idx)
            for v in VARS:
                d = pd.DataFrame({'x': X[v], 'y': y}).dropna()
                if len(d) < 100: continue
                q = pd.qcut(d.x.rank(method='first'), 5, labels=False) + 1
                mu, md = d.y.mean(), d.y.median()
                g = d.y.groupby(q)
                e = q.isin([1, 5]); b, t = nwt(d.y[e].values, (q[e] == 5).astype(float).values, h + 1)
                rec = dict(family=fam, var=v, cross=f'{A}-{B}', h=h, n=len(d),
                           mean=[r4(g.mean()[k] - mu) for k in range(1, 6)], med=[r4(g.median()[k] - md) for k in range(1, 6)],
                           all_mean=r4(mu), all_med=r4(md), spread=r4(b), spread_t=r4(t))
                rr = pd.DataFrame({'q': RT[v], 'y': y}).dropna()
                if len(rr) >= 100 and rr.q.nunique() == 5:
                    mu2, md2 = rr.y.mean(), rr.y.median(); g2 = rr.y.groupby(rr.q)
                    e2 = rr.q.isin([1, 5]); b2, t2 = nwt(rr.y[e2].values, (rr.q[e2] == 5).astype(float).values, h + 1)
                    rec.update(rt_mean=[r4(g2.mean()[k] - mu2) for k in range(1, 6)], rt_med=[r4(g2.median()[k] - md2) for k in range(1, 6)],
                               rt_n=[int((rr.q == k).sum()) for k in range(1, 6)], rt_spread=r4(b2), rt_spread_t=r4(t2))
                rows.append(rec)
out = 'data/regime_model/macro_crosses/quintile_matrix.json'
json.dump({'rows': rows, 'meta': {'vars': VARS, 'hs': HS, 'note': __doc__}}, open(out, 'w'), separators=(',', ':'))
print(len(rows), 'rows', os.path.getsize(out) // 1024, 'KB')
