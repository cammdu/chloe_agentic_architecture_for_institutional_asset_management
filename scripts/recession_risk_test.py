"""US recession risk test, as pre-registered in taa_inputs/config_recession_risk.json (commit b52218a).

Signals scored on the 2y Treasuries - Baa cross with the unchanged walk-forward code of macro_cross_study.py:
  us_recession_risk  NY Fed-style probit P(NBER recession in 12 months | 10y - 3m spread), refit every month on
                     point-in-time labels (NBER months count only once announced; targets at least 24 months old)
  sahm_realtime      FRED SAHMREALTIME, lagged one month
  downturn_odds      existing p_rec (reference), raw_spread (information)
Writes data/regime_model/recession_risk/* only. Touches nothing used by the heat map or deck.

Run:  python scripts/recession_risk_test.py <path to SAHMREALTIME csv>
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
SAHM_CSV = sys.argv[1]; sys.argv = ['x']
import macro_cross_study as m
from regime_model.pit_data import PointInTimeStore
from regime_model.realtime_key import realtime_usrec

CFG = json.load(open(os.path.join(ROOT, 'taa_inputs/config_recession_risk.json')))
CFGT = json.load(open(os.path.join(ROOT, 'taa_inputs/config_tilt.json')))
OUT = os.path.join(ROOT, 'data/regime_model/recession_risk'); os.makedirs(OUT, exist_ok=True)
TODAY = pd.Timestamp('2026-12-08')
me = lambda s: s.set_axis(s.index + pd.offsets.MonthEnd(0))

# ---------------------------------------------------------------- spread and labels
store = PointInTimeStore(cache_dir=os.path.join(ROOT, 'data/regime_model/pit'), api_key='unused', max_age_days=1e7)
gs10 = me(store.as_of('GS10', TODAY)); tb = me(store.as_of('TB3MS', TODAY))
d = tb / 100; bey = 100 * 365 * d / (360 - 91 * d)
spread = (gs10 - bey).dropna()
final_usrec = store.as_of('USREC', TODAY)
final = me(final_usrec).astype(int)


def probit(X, y, it=50):
    b = np.zeros(X.shape[1])
    for _ in range(it):
        z = X @ b; p = np.clip(ndtr(z), 1e-10, 1 - 1e-10)
        phi = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        g = X.T @ (phi * (y - p) / (p * (1 - p)))
        W = phi ** 2 / (p * (1 - p))
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, g); b += step
        if np.max(np.abs(step)) < 1e-9: break
    return b


S0 = pd.Timestamp('1959-01-31')
months = pd.date_range('1989-01-31', '2026-11-30', freq='ME')
prob, base, coefs = {}, {}, {}
for t in months:
    lab = realtime_usrec(final_usrec, t)
    lab.index = lab.index + pd.offsets.MonthEnd(0)
    last_target = t - pd.offsets.MonthEnd(24)
    s_idx = spread.index[(spread.index >= S0) & (spread.index + pd.offsets.MonthEnd(12) <= last_target)]
    y = lab.reindex(s_idx + pd.offsets.MonthEnd(12)).to_numpy(float)
    X = np.c_[np.ones(len(s_idx)), spread.reindex(s_idx).to_numpy()]
    ok = ~np.isnan(y)
    b = probit(X[ok], y[ok])
    if t in spread.index:
        prob[t] = float(ndtr(b[0] + b[1] * spread[t]))
    base[t] = float(y[ok].mean()); coefs[t] = b.tolist()
risk = pd.Series(prob).sort_index()

sahm = pd.read_csv(SAHM_CSV); sahm.columns = ['date', 'v']
sahm = pd.Series(pd.to_numeric(sahm['v'], errors='coerce').values, index=pd.to_datetime(sahm['date']) + pd.offsets.MonthEnd(0)).dropna()
sahm_lag = sahm.shift(1, freq='ME')   # value for month t-1, known at end of month t

V = m.variables()
SIG = {'us_recession_risk': risk, 'sahm_realtime': sahm_lag, 'downturn_odds': V['p_rec'], 'raw_spread': spread}

# ---------------------------------------------------------------- scoring on ust2 - baa
R = m.assets()
idx = pd.date_range(m.T0, m.T1, freq='ME'); nxt = idx + pd.offsets.MonthEnd(1)
A, B = 'ust2', 'baa'; c = (m.CFG['assets'][A]['cost_bp'] + m.CFG['assets'][B]['cost_bp']) / 1e4
r1 = (R[A] - R[B]).reindex(nxt).to_numpy()


def nw_t(x, lags):
    x = np.asarray(x); x = x[~np.isnan(x)]; n = len(x); u = x - x.mean(); s = u @ u / n
    for l in range(1, lags + 1): s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return x.mean() / np.sqrt(s / n)


rows = []
for name, sig in SIG.items():
    x = sig.reindex(idx).to_numpy()
    for h in [3, 6, 12]:
        y = m.fwd(R[A], R[B], h, 0).reindex(idx).to_numpy()
        rec = dict(signal=name, h=h)
        dd = pd.DataFrame({'x': x, 'y': y}).dropna()
        z = (dd - dd.mean()) / dd.std()
        bfs, tfs, _ = m.ols(z.y.to_numpy(), np.c_[np.ones(len(z)), z.x.to_numpy()], h + 1)
        rec.update(full_beta=bfs[1], full_t=tfs[1])
        f, mu, b_exp, _ = m.walk_forward(x, y, h, 0)
        o = (idx >= m.OOS0) & ~np.isnan(f) & ~np.isnan(y)
        e1, e0 = (y[o] - f[o]) ** 2, (y[o] - mu[o]) ** 2
        rec['oos_r2'] = 1 - e1.sum() / e0.sum()
        tcw = m.nw_t_mean(e0 - e1 + (mu[o] - f[o]) ** 2, h + 1); rec['cw_t'] = tcw; rec['cw_p'] = m.pnorm1(tcw)
        w = m.positions(f, h)
        pnl = w * r1 - np.abs(np.diff(np.r_[0.0, np.nan_to_num(w)])) * c
        po = pnl[(idx >= m.OOS0) & ~np.isnan(pnl)]
        rec['net_sharpe'] = po.mean() / po.std() * np.sqrt(12); rec['net_ret_pa'] = po.mean() * 12
        rec['wf_beta_last'] = b_exp[~np.isnan(b_exp)][-1]
        rec['n_oos'] = int(o.sum())
        # tilt rule (config_tilt.json), timing leg vs static
        s0 = np.sign(mu); dz = pd.Series(f - mu, index=idx)
        zz = (dz / dz.rolling(60, min_periods=24).std().shift(1)).to_numpy()
        hold = lambda w: pd.Series(w).rolling(h, min_periods=h).mean().to_numpy()
        pn = {}
        for k, ww in {'static': hold(s0), 'tilt': hold(s0 * np.clip(1 + 0.5 * zz * s0, 0, 2))}.items():
            tc = np.abs(np.diff(np.r_[0.0, np.nan_to_num(ww)])) * c
            s = pd.Series(ww * r1 - tc, index=nxt); pn[k] = s[s.index > m.OOS0]
        dfp = pd.DataFrame(pn).dropna()
        rec['tilt_timing_t'] = nw_t((dfp.tilt - dfp.static).values, h + 1)
        rows.append(rec)
res = pd.DataFrame(rows)

# ---------------------------------------------------------------- classification check (final NBER labels)
ev = pd.DataFrame({'p': risk, 'base': pd.Series(base)}).dropna()
ev['y'] = final.reindex(ev.index + pd.offsets.MonthEnd(12)).to_numpy()
ev = ev[(ev.index >= '1992-01-31') & (ev.index + pd.offsets.MonthEnd(12) <= pd.Timestamp('2025-12-31'))].dropna()
def auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    return float(np.mean([(a > neg).mean() + 0.5 * (a == neg).mean() for a in pos]))
brier = lambda p: float(np.mean((p - ev.y) ** 2))
cls = dict(n=len(ev), recession_targets=int(ev.y.sum()), auc=auc(ev.p.values, ev.y.values),
           brier=brier(ev.p), brier_base=brier(ev.base), brier_skill=1 - brier(ev.p) / brier(ev.base))

# ---------------------------------------------------------------- verdict
r12 = res[res.h == 12].set_index('signal')
rr, so, dt = r12.loc['us_recession_risk'], r12.loc['sahm_realtime'], r12.loc['downturn_odds']
verdict = dict(
    works=bool(rr.oos_r2 > 0 and rr.cw_p < 0.05),
    at_least_as_good=bool(rr.oos_r2 >= dt.oos_r2),
    sahm_confirms=bool(np.sign(so.wf_beta_last) == np.sign(rr.wf_beta_last) and so.oos_r2 > 0))
latest = dict(month=str(risk.index[-1].date()), us_recession_risk=risk.iloc[-1], spread=float(spread.iloc[-1]),
              sahm_latest_month=str(sahm.index[-1].date()), sahm=float(sahm.iloc[-1]),
              probit_coefs_latest=coefs[risk.index[-1]])

res.to_csv(os.path.join(OUT, 'scores.csv'), index=False)
pd.DataFrame({'us_recession_risk': risk, 'spread_bey': spread, 'sahm_lag1': sahm_lag}).loc['1989':].to_csv(os.path.join(OUT, 'signals.csv'))
json.dump(dict(scores=rows, classification_12m=cls, verdict=verdict, latest=latest), open(os.path.join(OUT, 'results.json'), 'w'), indent=1, default=float)
pd.set_option('display.width', 200)
print(res.round(3).to_string(index=False)); print(cls); print(verdict); print(latest)
