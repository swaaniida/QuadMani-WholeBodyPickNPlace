"""Aggregate npz logs: per-seed metric -> mean +- std over seeds."""
import numpy as np, glob, sys, re, json
from collections import defaultdict
def ma(v,k=25):                       # 0.5 s moving average (one 2 Hz gait cycle)
    c=np.cumsum(np.concatenate([np.zeros((1,)+v.shape[1:]),v]),0); return (c[k:]-c[:-k])/k
def met(x,fell,lo,hi):
    o={'fall':100*fell.mean()}; v=x[:,~fell]
    if v.shape[1]==0: return o
    r=lambda z: float(np.sqrt(np.mean(z**2))); ee=1e3*np.linalg.norm(v[...,4:7],axis=-1); dv=v[...,0]-v[...,2]; dw=v[...,1]-v[...,3]
    o.update(ee=ee.mean(),ee95=np.quantile(ee,.95),over50=100*(ee>50).mean(),xy=1e3*np.linalg.norm(v[...,4:6],axis=-1).mean(),dz=1e3*v[...,6].mean(),orn=57.296*v[...,7].mean(),orn95=57.296*np.quantile(v[...,7],.95),
        vx=v[...,0].mean(),vrmse=r(dv),vrmse_ma=r(ma(dv)),yaw=v[...,1].mean(),wrmse=r(dw),wrmse_ma=r(ma(dw)),vy=r(v[...,31]),h=v[...,8].mean(),pitch=57.296*v[...,10].mean(),
        **{'c%d'%j:100*(v[...,11+j]>2).mean() for j in range(4)}, tau2=np.quantile(np.abs(v[...,24:30]).max(-1),.99), sat=100*(np.abs(v[...,24:30]).max(-1)>=1).mean(),
        jl=100*(np.minimum(v[...,18:24]-lo,hi-v[...,18:24]).min(-1)<.02).mean(),gz=v[...,16].mean())
    return o
def agg(rows):
    ks=sorted({k for r in rows for k in r}); return {k:(np.mean([r[k] for r in rows if k in r]),np.std([r[k] for r in rows if k in r],ddof=1) if len(rows)>1 else 0.) for k in ks}
runs=defaultdict(list)
for f in sorted(glob.glob('out/*.npz')):
    m=re.match(r'out/(.*)_s(\d+)(_d0)?\.npz',f); runs[m.group(1)+(m.group(3) or '')].append(np.load(f))
COM=['stand','forward_0.4','forward_0.8','backward_0.4','turn_0.6','forward_turn']; res={}
show=['fall','ee','ee95','over50','xy','dz','orn','orn95','vx','vrmse','vrmse_ma','yaw','wrmse','wrmse_ma','h','pitch','c0','c1','c2','c3','tau2','sat','jl']
for name,ds in runs.items():
    print('\n##',name,'seeds',len(ds),'mass',round(float(ds[0]['mass']),1)); sel={}
    if 'fixed' in name:
        fl=lambda d:d['goal']>=4
        for c in COM:
            for k in (0,1): sel['%s/%s'%(c,('air','floor')[k])]=lambda d,c=c,k=k:(d['case']==c)&(fl(d)==k)
        for k in (0,1): sel['ALL walk/%s'%('air','floor')[k]]=lambda d,k=k:(d['case']!='stand')&(fl(d)==k)
        sel['ALL walk']=lambda d:d['case']!='stand'; sel['ALL stand']=lambda d:d['case']=='stand'; sel['ALL']=lambda d:d['case']!=''
        if '-g' in sys.argv:
            for g in range(8): sel['stand/goal%d'%g]=lambda d,g=g:(d['case']=='stand')&(d['goal']==g)
            for g in range(8): sel['walk/goal%d'%g]=lambda d,g=g:(d['case']!='stand')&(d['goal']==g)
    else:
        for c in ('stand','walk'): sel[c]=lambda d,c=c:d['case']==c
    print('%-20s'%'case',' '.join('%12s'%s for s in show)); res[name]={}
    for s,fn in sel.items():
        a=agg([met(d['x'][:,fn(d)],d['fell'][fn(d)],d['lo'],d['hi']) for d in ds]); res[name][s]={k:[float(q) for q in v] for k,v in a.items()}
        print('%-20s'%s,' '.join(('%12s'%('%.3g±%.1g'%a[k] if k in a else '-')) for k in show))
    if 'native' in name:                  # samples pooled per seed: held goals, low goals
        for c in ('stand','walk'):
            for tag,cond in (('held',lambda v:v[...,15]>0),('moving',lambda v:v[...,15]==0),('low goal <15 cm*',lambda v:v[...,16]<.15*(1.56 if name.startswith('b1') else 1))):
                r=[]
                for d in ds:
                    v=d['x'][:,(d['case']==c)&~d['fell']]; m=cond(v); e=1e3*np.linalg.norm(v[...,4:7],axis=-1)[m]; r.append((e.mean(),np.quantile(e,.95),57.296*v[...,7][m].mean(),100*m.mean()))
                r=np.array(r); print('  %s %-18s ee %.1f±%.1f p95 %.0f orn %.1f±%.1f  share %.0f%%'%(c,tag,r[:,0].mean(),r[:,0].std(ddof=1),r[:,1].mean(),r[:,2].mean(),r[:,2].std(ddof=1),r[:,3].mean()))
json.dump(res,open('out/summary.json','w'),indent=1)
