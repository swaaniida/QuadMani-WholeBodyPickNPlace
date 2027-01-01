import wandb,datetime as D,numpy as np
from concurrent.futures import ThreadPoolExecutor as P
api=wandb.Api(timeout=40); K=D.timezone(D.timedelta(hours=9)); W=('final_seed1','final2_seed1','cmp_HW2c_seed1','diag_HW2c_yawW2')
runs=[r for r in api.runs('quadruped_capstone/as2rebot-low',per_page=60) if r.name in W]
t0=D.datetime(2027,1,1,4,0,tzinfo=K).timestamp()
def f(r):
    c=['Perf/collection time','Perf/learning_time']
    return r.name,np.array([[x['_step'],x['_timestamp'],x[c[0]],x[c[1]]] for x in r.scan_history(keys=['_step','_timestamp']+c,page_size=5000)],float)
d=dict(P(4).map(f,runs)); print('hour  '+'  '.join('%-22s'%n for n in d))
for h in range(0,24):
    a=[]
    for n,T in d.items():
        q=T[(T[:,1]>=t0+h*3600)&(T[:,1]<t0+(h+1)*3600)]; a.append('%-22s'%('%5d coll %.2f lrn %.2f'%(q[-1,0],np.median(q[:,2]),np.median(q[:,3])) if len(q)>20 else '-'))
    print(D.datetime.fromtimestamp(t0+h*3600,K).strftime('%H:%M'),'  '.join(a))
for r in runs:
    if r.name=='final_seed1':
        s=r.history(stream='systemMetrics',samples=600,pandas=True); s=s.sort_values('_timestamp'); cs=[c for c in s.columns if any(k in c for k in('cpu','memory','proc','gpu.0'))]; 
        g=s.groupby(((s['_timestamp']-t0)//7200).astype(int))[cs].mean().round(2); print(g.T.to_string())
