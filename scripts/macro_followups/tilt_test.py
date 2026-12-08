"""Tilt version of the money test, as pre-registered in taa_inputs/config_tilt.json."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv = ['x']
import macro_cross_study as m
CFGT = json.load(open('taa_inputs/config_tilt.json'))
R = m.assets(); V = m.variables()
idx = pd.date_range(m.T0, m.T1, freq='ME')
cost = {k: v['cost_bp'] / 1e4 for k, v in m.CFG['assets'].items()}
nxt = idx + pd.offsets.MonthEnd(1)

def nw_t(x, lags):
    x = np.asarray(x); x = x[~np.isnan(x)]; n = len(x); u = x - x.mean()
    s = u @ u / n
    for l in range(1, lags + 1): s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(s / n)

def st(r):
    r = r.dropna(); c = (1 + r).cumprod()
    return dict(ann=r.mean() * 12, vol=r.std() * np.sqrt(12), sharpe=r.mean() / r.std() * np.sqrt(12), mdd=(c / c.cummax() - 1).min(), n=len(r))

out, P = {}, {}
for p in CFGT['picks']:
    v, A, B, h = p['var'], p['A'], p['B'], p['h']
    y = m.fwd(R[A], R[B], h, 0).reindex(idx).to_numpy(); x = V[v].reindex(idx).to_numpy()
    f, mu, b, _ = m.walk_forward(x, y, h, 0)
    s0 = np.sign(mu)
    d = pd.Series(f - mu, index=idx)
    sd = d.rolling(60, min_periods=24).std().shift(1)
    z = (d / sd).to_numpy()
    tilt_sz = np.clip(1 + 0.5 * z * s0, 0, 2)
    xs = V[v].dropna(); e = np.full(len(idx), np.nan)
    for i, t in enumerate(idx):
        hist = xs[xs.index <= t]
        if len(hist) < 60 or np.isnan(x[i]): continue
        lo, hi = np.quantile(hist.values, [.2, .8]); e[i] = 1 if x[i] > hi else (-1 if x[i] < lo else 0)
    ext_sz = 1 + 0.5 * e * np.sign(b) * s0
    hold = lambda w: pd.Series(w).rolling(h, min_periods=h).mean().to_numpy()
    W = {'static': hold(s0), 'tilt': hold(s0 * tilt_sz), 'extremes': hold(s0 * ext_sz), 'sign_trade': m.positions(f, h)}
    r1 = (R[A] - R[B]).reindex(nxt).to_numpy(); c = cost[A] + cost[B]
    pnl = {}
    for k, w in W.items():
        w0 = np.nan_to_num(w); tc = np.abs(np.diff(np.r_[0.0, w0])) * c
        s = pd.Series(w * r1 - tc, index=nxt); pnl[k] = s[(s.index > m.OOS0)]
    df = pd.DataFrame(pnl).dropna()
    res = {k: st(df[k]) for k in df}
    for k in ('tilt', 'extremes'):
        leg = df[k] - df['static']
        res[k]['timing_leg_ann'] = leg.mean() * 12; res[k]['timing_leg_t'] = nw_t(leg.values, h + 1)
        res[k]['adds_value'] = bool(res[k]['timing_leg_t'] > 1.65)
    res['share_months_extreme'] = float(np.nanmean(np.abs(e[idx >= m.OOS0])))
    res['share_tilt_capped'] = float(np.nanmean((tilt_sz[idx >= m.OOS0] <= 0) | (tilt_sz[idx >= m.OOS0] >= 2)))
    out[f"{v}: {A}-{B} {h}m"] = res; P[v] = df

# portfolio of the three predictive picks: equal risk using each pick's static trailing vol, then 5% target
port = {}
keys = ['dvix', 'infl_dir', 'p_rec']
for k in ('static', 'tilt', 'extremes', 'sign_trade'):
    cols = {}
    for v in keys:
        df = P[v]; vol = df['static'].rolling(36, min_periods=24).std().shift(1) * np.sqrt(12)
        cols[v] = df[k] * (0.05 / vol).clip(upper=10)
    port[k] = pd.DataFrame(cols).dropna().mean(axis=1)
pstat = {}
for k, s in port.items():
    vol = port['static'].rolling(36, min_periods=24).std().shift(1) * np.sqrt(12)
    pstat[k] = st((s * (0.05 / vol).clip(upper=5)).dropna())
for k in ('tilt', 'extremes'):
    leg = port[k] - port['static']; pstat[k]['timing_leg_t'] = nw_t(leg.values, 13); pstat[k]['timing_leg_ann_raw'] = leg.mean() * 12
out['portfolio_3_predictive'] = pstat
os.makedirs('data/regime_model/macro_crosses', exist_ok=True)
json.dump(out, open('data/regime_model/macro_crosses/tilt_test.json', 'w'), indent=1, default=float)
for k, r in out.items():
    print('\n==', k)
    for kk, vv in r.items():
        print('  ', kk, {a: round(b, 3) if isinstance(b, float) else b for a, b in vv.items()} if isinstance(vv, dict) else round(vv, 3))
