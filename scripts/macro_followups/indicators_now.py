"""Where each macro signal stands now (heat-map chart data).
Latest complete month: November 2026. Inflation uses core CPI as first published and known at month-end (October CPI);
recession odds are the real-time cycle model's latest reading; VIX change is November's (log change), plus December to date
from a keyless FRED download of VIXCLS passed as argv[1]. Percentile and quintile are against the signal's monthly history
from January 1992 to the latest month. Display units: inflation in pp, recession odds in %, VIX change in % (log x100)."""
import os, sys, json, numpy as np, pandas as pd
vix_new = sys.argv[1] if len(sys.argv) > 1 else None
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
LAST = pd.Timestamp('2026-11-30')
V = m.variables().loc[:LAST]
scale = {'infl_level': 1, 'infl_dir': 1, 'p_rec': 100, 'dvix': 100}
names = {'infl_level': 'Core inflation', 'infl_dir': 'Inflation direction', 'p_rec': 'Recession odds', 'dvix': 'Change in VIX'}
units = {'infl_level': '%', 'infl_dir': ' pp', 'p_rec': '%', 'dvix': '%'}
asof = {'infl_level': 'Oct 2026 CPI, known at end-Nov', 'infl_dir': 'Oct 2026 CPI vs 6 months earlier, known at end-Nov',
        'p_rec': 'Model reading for Nov 2026', 'dvix': 'November 2026'}
rows = []
for v, k in scale.items():
    x = (V[v].loc['1992-01-31':] * k).dropna()
    cur = float(x.iloc[-1]); cuts = np.quantile(x.values, [.2, .4, .6, .8])
    back = lambda n: float(x.iloc[-1 - n]) if len(x) > n else None
    r = dict(var=v, name=names[v], unit=units[v], asof=asof[v], date=str(x.index[-1].date()), value=round(cur, 3),
             pct=round(float((x.values <= cur).mean()), 4), quintile=f'Q{int(np.searchsorted(cuts, cur, side="right")) + 1}',
             v1=round(back(1), 3), v3=round(back(3), 3), v6=round(back(6), 3), v12=round(back(12), 3),
             chg1=round(cur - back(1), 3), chg3=round(cur - back(3), 3), chg6=round(cur - back(6), 3), chg12=round(cur - back(12), 3),
             cuts=json.dumps([round(float(c), 3) for c in cuts]), hist=json.dumps([round(float(z), 3) for z in x.values]),
             recent=json.dumps([[str(d.date()), round(float(z), 3)] for d, z in x.iloc[-13:].items()]), n=len(x))
    if v == 'dvix' and vix_new:
        s = pd.read_csv(vix_new, na_values='.'); s.columns = ['date', 'value']; s['date'] = pd.to_datetime(s['date'])
        s = s.dropna().set_index('date')['value'].astype(float)
        nov = float(V['_lnvix'].loc[LAST]); last_d = s.index[-1]
        r.update(mtd=round(100 * (np.log(s.iloc[-1]) - nov), 2), mtd_date=last_d.strftime('%-d %b %Y'), vix_level=float(s.iloc[-1]))
    rows.append(r)
json.dump({'rows': rows, 'meta': [{'label': 'indicators_now.py', 'value': open(__file__).read(), 'type': 'code', 'lang': 'python'}]},
          open('data/regime_model/macro_crosses/indicators_now.json', 'w'), indent=1)
for r in rows: print({k: v for k, v in r.items() if k not in ('hist', 'recent')})
