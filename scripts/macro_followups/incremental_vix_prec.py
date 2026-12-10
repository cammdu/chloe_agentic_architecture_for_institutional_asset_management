import sys,numpy as np,pandas as pd
import os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.argv=['x']
import macro_cross_study as m
R=m.assets(); V=m.variables()
idx=pd.date_range(m.T0,m.T1,freq='ME')
h=3
y=m.fwd(R['aaa'],R['baa'],h,0).reindex(idx)
X=V[['dvix','p_rec']].reindex(idx)
d=pd.concat([X,y.rename('y')],axis=1)
n=len(d); OOS=m.OOS0
def wf(cols):
    f=np.full(n,np.nan); mu=np.full(n,np.nan)
    for t in range(n):
        e=t-h
        if e<0 or d[cols].iloc[t].isna().any(): continue
        tr=d.iloc[:e+1].dropna(subset=cols+['y'])
        if len(tr)<60: continue
        Z=np.c_[np.ones(len(tr)),tr[cols].to_numpy()]
        b=np.linalg.lstsq(Z,tr.y.to_numpy(),rcond=None)[0]
        f[t]=np.r_[1,d[cols].iloc[t].to_numpy()]@b; mu[t]=tr.y.mean()
    return f,mu
F={}
for k,c in [('A',['dvix']),('B',['p_rec']),('C',['dvix','p_rec'])]:
    F[k],mu=wf(c)
yv=d.y.to_numpy(); o=(idx>=OOS)&~np.isnan(yv)&~np.isnan(F['C'])&~np.isnan(F['A'])&~np.isnan(F['B'])
def r2(f,b): return 1-np.sum((yv[o]-f[o])**2)/np.sum((yv[o]-b[o])**2)
def cw(big,small):
    e1=(yv[o]-small[o])**2; e2=(yv[o]-big[o])**2; adj=e1-(e2-(small[o]-big[o])**2)
    t=m.nw_t_mean(adj,h+1); return t,m.pnorm1(t)
out=[]
for k in 'ABC':
    t,p=cw(F[k],mu); out.append((k,r2(F[k],mu),t,p))
print('n OOS',o.sum(), d.index[o][0].date(), d.index[o][-1].date())
for r in out: print('model %s OOS R2 vs mean %.4f  CW t %.2f p %.4f'%r)
print('C vs A (p_rec adds beyond VIX): R2 %.4f CW t %.2f p %.4f'%((r2(F['C'],F['A']),)+cw(F['C'],F['A'])))
print('C vs B (VIX adds beyond p_rec): R2 %.4f CW t %.2f p %.4f'%((r2(F['C'],F['B']),)+cw(F['C'],F['B'])))
# full-sample in-sample, standardised, NW
dd=d.dropna(); z=(dd-dd.mean())/dd.std()
for cols in [['dvix'],['p_rec'],['dvix','p_rec']]:
    b,t,a=m.ols(z.y.to_numpy(),np.c_[np.ones(len(z)),z[cols].to_numpy()],h+1)
    print(cols,'beta',np.round(b[1:],3),'t',np.round(t[1:],2),'adjR2 %.3f'%a)
print('corr dvix p_rec %.3f'%dd[['dvix','p_rec']].corr().iloc[0,1])
# subperiods OOS R2
for lo,hi in [('2002','2014'),('2015','2026')]:
    oo=o&(idx>=pd.Timestamp(lo))&(idx<=pd.Timestamp(hi+'-12-31'))
    s=lambda f,b:1-np.sum((yv[oo]-f[oo])**2)/np.sum((yv[oo]-b[oo])**2)
    print(lo,hi,'A %.3f B %.3f C %.3f  C|A %.3f C|B %.3f'%(s(F['A'],mu),s(F['B'],mu),s(F['C'],mu),s(F['C'],F['A']),s(F['C'],F['B'])))
