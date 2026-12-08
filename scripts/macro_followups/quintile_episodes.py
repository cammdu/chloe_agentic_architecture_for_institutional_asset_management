"""Episodes per signal quintile (heat-map table). An episode is a run of consecutive monthly readings in the same quintile.
For each signal and quintile: observations, distinct episodes, and the largest episode's share of observations (with its dates).
Full sample: quintiles of the signal over 1992-2026. Real time: from 2002, cut-offs from the signal's own history to each month (min 60 obs)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
V = m.variables(); idx = pd.date_range(m.T0, m.T1, freq='ME')

def episodes(q):
    q = q.dropna().astype(int); out = {k: [] for k in range(1, 6)}
    prev_t, prev_k, start, n = None, None, None, 0
    for t, k in q.items():
        consecutive = prev_t is not None and t == prev_t + pd.offsets.MonthEnd(1)
        if consecutive and k == prev_k: n += 1
        else:
            if prev_k is not None: out[prev_k].append((start, prev_t, n))
            start, n = t, 1
        prev_t, prev_k = t, k
    if prev_k is not None: out[prev_k].append((start, prev_t, n))
    return out

rows = []
for v in ['infl_level', 'infl_dir', 'p_rec', 'dvix']:
    x = V[v].reindex(idx).dropna()
    full = pd.qcut(x.rank(method='first'), 5, labels=False) + 1
    xs = V[v].dropna(); rt = pd.Series(np.nan, index=idx)
    for t in idx[idx >= m.OOS0]:
        hist = xs[xs.index <= t]
        if len(hist) >= 60 and t in xs.index:
            rt[t] = np.searchsorted(np.quantile(hist.values, [.2, .4, .6, .8]), xs[t], side='right') + 1
    for sample, q in (('full', full), ('rt', rt)):
        for k, eps in episodes(q).items():
            nobs = sum(e[2] for e in eps); big = max(eps, key=lambda e: e[2]) if eps else None
            rows.append(dict(var=v, sample=sample, q=f'Q{k}', obs=nobs, episodes=len(eps),
                             largest=big[2] if big else 0, largest_share=round(big[2] / nobs, 4) if nobs else None,
                             largest_from=big[0].strftime('%b %Y') if big else '', largest_to=big[1].strftime('%b %Y') if big else '',
                             avg_len=round(nobs / len(eps), 2) if eps else None))
json.dump({'rows': rows, 'meta': [{'label': 'quintile_episodes.py', 'value': open(__file__).read(), 'type': 'code', 'lang': 'python'}]},
          open('data/regime_model/macro_crosses/quintile_episodes.json', 'w'), indent=1)
for r in rows: print(r['var'], r['sample'], r['q'], r['obs'], r['episodes'], r['largest_share'], r['largest_from'], r['largest_to'])
