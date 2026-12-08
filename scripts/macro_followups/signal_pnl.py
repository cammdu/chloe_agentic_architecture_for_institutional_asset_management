import sys,json,numpy as np,pandas as pd
import os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv=['x']
import macro_cross_study as m
R=m.assets(); V=m.variables()
idx=pd.date_range(m.T0,m.T1,freq='ME')
cost={k:v['cost_bp']/1e4 for k,v in m.CFG['assets'].items()}
picks=[('dvix','aaa','baa',3,'Change in VIX: AAA − Baa'),('infl_dir','cash','us_eq',6,'Inflation direction: cash − US equities'),('p_rec','ust2','baa',12,'Recession odds: 2y Treasuries − Baa')]
out={};P={}
for v,A,B,h,lab in picks:
    y=m.fwd(R[A],R[B],h,0).reindex(idx).to_numpy(); x=V[v].reindex(idx).to_numpy()
    f,mu,_,_=m.walk_forward(x,y,h,0)
    w=m.positions(f,h)
    r1=(R[A]-R[B]).reindex(idx+pd.offsets.MonthEnd(1)).to_numpy()
    pnl=w*r1-np.abs(np.diff(np.r_[0.0,np.nan_to_num(w)]))*(cost[A]+cost[B])
    s=pd.Series(pnl,index=idx+pd.offsets.MonthEnd(1)); s=s[s.index>m.OOS0].dropna()
    hold=pd.Series(np.sign(np.nanmean(y))*r1,index=s.index.union(idx+pd.offsets.MonthEnd(1))).reindex(s.index)
    # buy-and-hold in direction of expanding mean (benchmark)
    bm=pd.Series(np.sign(mu)*r1,index=idx+pd.offsets.MonthEnd(1)).reindex(s.index)
    # scale to 5% vol using trailing 36m realised vol of the strategy (known at t)
    vol=s.rolling(36,min_periods=24).std().shift(1)*np.sqrt(12)
    sc=(0.05/vol).clip(upper=10)
    ss=(s*sc).dropna()
    def st(r): 
        r=r.dropna(); c=(1+r).cumprod(); dd=(c/c.cummax()-1).min()
        return dict(ann=r.mean()*12, vol=r.std()*np.sqrt(12), sharpe=r.mean()/r.std()*np.sqrt(12), hit=(r>0).mean(), mdd=dd, n=len(r))
    out[lab]=dict(raw=st(s),bench=st(bm),scaled=st(ss),pos_years=float(((1+ss).groupby(ss.index.year).prod()-1>0).mean()))
    P[lab]=ss
C=pd.DataFrame(P).dropna(); comb=C.mean(axis=1)
vol=comb.rolling(36,min_periods=24).std().shift(1)*np.sqrt(12); comb5=(comb*(0.05/vol).clip(upper=5)).dropna()
def st(r):
    c=(1+r).cumprod(); return dict(ann=r.mean()*12, vol=r.std()*np.sqrt(12), sharpe=r.mean()/r.std()*np.sqrt(12), hit=(r>0).mean(), mdd=(c/c.cummax()-1).min(), n=len(r), start=str(r.index[0].date()), end=str(r.index[-1].date()))
out['combined']=st(comb5); out['combined_pos_years']=float(((1+comb5).groupby(comb5.index.year).prod()-1>0).mean())
out['corr']=C.corr().round(2).values.tolist()
yr=((1+comb5).groupby(comb5.index.year).prod()-1).round(4)
out['combined_by_year']=yr.to_dict()
cum={k:((1+P[k].loc[comb5.index[0]:]).cumprod()).resample('QE').last().round(4).to_dict() for k in P}
cum['combined']=((1+comb5).cumprod()).resample('QE').last().round(4).to_dict()
json.dump({'stats':out,'cum':{k:{str(d.date()):v for d,v in s.items()} for k,s in cum.items()}},open('data/regime_model/macro_crosses/signal_pnl.json','w'),indent=1,default=float)
for k,v in out.items(): print(k,v if not isinstance(v,dict) else {a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()} )
