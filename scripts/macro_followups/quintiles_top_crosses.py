import sys,json,numpy as np,pandas as pd
import os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv=['x']
import macro_cross_study as m
R=m.assets(); V=m.variables()
idx=pd.date_range(m.T0,m.T1,freq='ME')
avg={k for k,v in m.CFG['assets'].items() if v.get('averaged')}
picks=[('dvix','aaa','baa',3,'Change in VIX','AAA − Baa'),('infl_dir','cash','us_eq',6,'Inflation direction','Cash − US equities'),
       ('p_rec','ust2','baa',12,'Recession odds','2y Treasuries − Baa'),('infl_level','cash','baa',12,'Core inflation level','Cash − Baa')]
def nwb(y,d,lags):
    X=np.c_[np.ones(len(y)),d]; b,t,_=m.ols(y,X[:,1:],lags) if False else (None,None,None)
    XtXi=np.linalg.inv(X.T@X); bb=XtXi@X.T@y; u=y-X@bb; se=m.nw_se(u,X,lags)
    return bb[1],bb[1]/se[1]
out={}
for v,A,B,hmain,vl,cl in picks:
    res={}
    for h in (1,3,6,12):
        sh=1 if (A in avg or B in avg) else 0
        y=m.fwd(R[A],R[B],h,sh).reindex(idx); x=V[v].reindex(idx)
        d=pd.DataFrame({'x':x,'y':y}).dropna()
        L=h+1
        # full-sample quintiles
        d['q']=pd.qcut(d.x,5,labels=False)+1
        allm,allmed=d.y.mean(),d.y.median()
        rows=[]
        for q in range(1,6):
            s=d.y[d.q==q]; b,t=nwb(d.y.values,(d.q==q).astype(float).values,L)
            rows.append(dict(q=q,n=int(len(s)),xlo=float(d.x[d.q==q].min()),xhi=float(d.x[d.q==q].max()),mean=float(s.mean()),median=float(s.median()),
                ex_mean=float(s.mean()-allm),ex_median=float(s.median()-allmed),t_vs_rest=float(t),share_above_med=float((s>allmed).mean())))
        e=d[d.q.isin([1,5])]; b,t=nwb(e.y.values,(e.q==5).astype(float).values,L)
        mono=float(pd.Series([r['mean'] for r in rows]).corr(pd.Series(range(5)),method='spearman'))
        monomed=float(pd.Series([r['median'] for r in rows]).corr(pd.Series(range(5)),method='spearman'))
        # real-time quintiles: cut-offs from x history up to t (min 60 obs), OOS from 2002
        xs=V[v].dropna(); rt=[]
        for t0 in d.index[d.index>=m.OOS0]:
            hist=xs[xs.index<=t0]
            if len(hist)<60: continue
            cuts=np.quantile(hist.values,[.2,.4,.6,.8]); q=int(np.searchsorted(cuts,d.x[t0],side='right'))+1
            # historical mean of y known at t0: outcomes fully realised by t0
            known=d.y[d.index<=t0-pd.offsets.MonthEnd(h+sh)]
            rt.append((t0,q,d.y[t0],known.mean(),known.median()))
        r=pd.DataFrame(rt,columns=['t','q','y','hm','hmed']).set_index('t')
        rrows=[]
        for q in range(1,6):
            s=r[r.q==q]
            rrows.append(dict(q=q,n=int(len(s)),mean=float(s.y.mean()),median=float(s.y.median()),ex_hist_mean=float((s.y-s.hm).mean()),ex_hist_median=float((s.y-s.hmed).median()),ex_oos_mean=float(s.y.mean()-r.y.mean())))
        e2=r[r.q.isin([1,5])]; b2,t2=nwb(e2.y.values,(e2.q==5).astype(float).values,L)
        res[h]=dict(n=int(len(d)),start=str(d.index[0].date()),end=str(d.index[-1].date()),all_mean=float(allm),all_median=float(allmed),
                    quintiles=rows,q5_q1=float(b),q5_q1_t=float(t),spearman_mean=mono,spearman_median=monomed,
                    realtime=dict(n=int(len(r)),all_mean=float(r.y.mean()),all_median=float(r.y.median()),quintiles=rrows,q5_q1=float(b2),q5_q1_t=float(t2)))
    out[v]=dict(signal=vl,cross=cl,A=A,B=B,h_main=hmain,by_h=res)
json.dump(out,open('data/regime_model/macro_crosses/quintiles_top_crosses.json','w'),indent=1)
pc=lambda z:f"{z*100:+6.2f}"
for v,o in out.items():
    h=o['h_main']; r=o['by_h'][h]
    print(f"\n== {o['signal']}: {o['cross']}, {h}m  n={r['n']} {r['start']}..{r['end']}  all mean {pc(r['all_mean'])} median {pc(r['all_median'])}")
    print(" q   n   x-range            mean  median  ex_mean ex_med  t_vs_rest  %>allmed")
    for q in r['quintiles']: print(f" {q['q']} {q['n']:4d} [{q['xlo']:7.3f},{q['xhi']:7.3f}] {pc(q['mean'])} {pc(q['median'])} {pc(q['ex_mean'])} {pc(q['ex_median'])} {q['t_vs_rest']:6.2f} {q['share_above_med']*100:5.0f}")
    print(f" Q5-Q1 {pc(r['q5_q1'])} t {r['q5_q1_t']:.2f}  spearman mean {r['spearman_mean']:.2f} median {r['spearman_median']:.2f}")
    rt=r['realtime']; print(f" REAL-TIME 2002+ n={rt['n']} all mean {pc(rt['all_mean'])}; Q5-Q1 {pc(rt['q5_q1'])} t {rt['q5_q1_t']:.2f}")
    for q in rt['quintiles']: print(f"   {q['q']} n{q['n']:4d} mean {pc(q['mean'])} med {pc(q['median'])} ex_hist_mean {pc(q['ex_hist_mean'])} ex_hist_med {pc(q['ex_hist_median'])}")
    print(" other horizons Q5-Q1 (t):",{hh:(round(o['by_h'][hh]['q5_q1']*100,2),round(o['by_h'][hh]['q5_q1_t'],2)) for hh in (1,3,6,12)})
