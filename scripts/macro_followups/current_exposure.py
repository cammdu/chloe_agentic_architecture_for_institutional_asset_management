"""Current target exposure under the pre-registered tilt rules (taa_inputs/config_tilt.json), using data through the latest
complete month (November 2026), plus how each trade did historically in the signal's current quintile (quintiles_top_crosses.json).
Exposure is the size along each trade's usual direction: 1x normal, 0x none, 2x double; averaged over the last h monthly signals."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
LAST = pd.Timestamp('2026-11-30')
R = m.assets(); V = m.variables(); idx = pd.date_range(m.T0, LAST, freq='ME')
Q = json.load(open('data/regime_model/macro_crosses/quintiles_top_crosses.json'))
nm = {'aaa': 'AAA', 'baa': 'Baa', 'ust2': '2y Treasuries', 'cash': 'cash', 'us_eq': 'US equities'}
picks = [('infl_dir', 'cash', 'us_eq', 6, 'Inflation direction'), ('p_rec', 'ust2', 'baa', 12, 'Recession odds'), ('dvix', 'aaa', 'baa', 3, 'Change in VIX')]
rows = []
for v, A, B, h, label in picks:
    y = m.fwd(R[A], R[B], h, 0).reindex(idx).to_numpy(); x = V[v].reindex(idx).to_numpy()
    f, mu, b, _ = m.walk_forward(x, y, h, 0)
    s0 = np.sign(mu); d = pd.Series(f - mu, index=idx); sd = d.rolling(60, min_periods=24).std().shift(1)
    z = (d / sd).to_numpy(); tilt = np.clip(1 + 0.5 * z * s0, 0, 2)
    xs = V[v].dropna(); e = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        hist = xs[xs.index <= t]
        if len(hist) < 60 or np.isnan(x[i]): continue
        lo, hi = np.quantile(hist.values, [.2, .8]); e[i] = 1 if x[i] > hi else (-1 if x[i] < lo else 0)
    ext = 1 + 0.5 * e * np.sign(b) * s0
    tilt_h = float(np.nanmean(tilt[-h:])); ext_h = float(np.nanmean(ext[-h:]))
    long_, short_ = (A, B) if s0[-1] > 0 else (B, A)
    # current full-sample quintile of the signal and the cross's history there (A-B sign), turned into the usual direction
    xx = V[v].loc['1992-01-31':LAST].dropna(); cuts = np.quantile(xx.values, [.2, .4, .6, .8]); q = int(np.searchsorted(cuts, xx.iloc[-1], side='right')) + 1
    qq = Q[v]['by_h'][str(h)]['quintiles'][q - 1]
    rows.append(dict(var=v, signal=label, trade=f"{nm[long_]} over {nm[short_]}", h=h, quintile=f'Q{q}',
                     usual=round(float(s0[-1] * Q[v]['by_h'][str(h)]['all_mean']) * 100, 2),
                     in_group=round(float(s0[-1] * qq['mean']) * 100, 2), vs_usual=round(float(s0[-1] * qq['ex_mean']) * 100, 2),
                     tilt_now=round(float(tilt[-1]), 2), tilt_target=round(tilt_h, 2), extremes_target=round(ext_h, 2),
                     forecast_gap_z=round(float(z[-1]), 2)))
json.dump({'rows': rows, 'meta': [{'label': 'current_exposure.py', 'value': open(__file__).read(), 'type': 'code', 'lang': 'python'}]},
          open('data/regime_model/macro_crosses/current_exposure.json', 'w'), indent=1)
for r in rows: print(r)
