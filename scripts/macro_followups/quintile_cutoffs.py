"""Signal quintile cut-offs over the study window (heat-map footnote data). Display units: inflation in pp, recession odds in %, VIX change in % (log change x100)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
V = m.variables(); idx = pd.date_range(m.T0, m.T1, freq='ME')
scale = {'infl_level': 1, 'infl_dir': 1, 'p_rec': 100, 'dvix': 100}
rows = []
for v, k in scale.items():
    x = V[v].reindex(idx).dropna() * k
    q = pd.qcut(x.rank(method='first'), 5, labels=False) + 1
    for i in range(1, 6):
        s = x[q == i]; rows.append(dict(var=v, q=f'Q{i}', lo=round(float(s.min()), 2), hi=round(float(s.max()), 2), months=int(len(s))))
code = open(__file__).read()
json.dump({'rows': rows, 'meta': [{'label': 'quintile_cutoffs.py', 'value': code, 'type': 'code', 'lang': 'python'}]},
          open('data/regime_model/macro_crosses/quintile_cutoffs.json', 'w'), indent=1)
for r in rows: print(r)
