import wandb,numpy as np,pickle
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
rs=[r for r in api.runs(P) if r.lastHistoryStep and r.lastHistoryStep>300]
def g(r):
    try:
        h=[(x['_step'],x['_timestamp']) for x in r.scan_history(keys=['_step','_timestamp'],page_size=5000)]
        return r.name,r.id,(r.config.get('options') or {}).get('num_envs'),np.array(h)
    except Exception as e: return r.name,r.id,None,None
with ThreadPoolExecutor(8) as e: D=[d for d in e.map(g,rs) if d[3] is not None and len(d[3])>50]
pickle.dump(D,open('/tmp/spd.pkl','wb'))
D.sort(key=lambda d:d[3][0,1])
# time bins of 10 min: count of active runs, s/it
t0=min(d[3][0,1] for d in D); 
res={}
for n,i,ne,h in D:
    for a in np.arange(h[0,1],h[-1,1]-600,600):
        m=(h[:,1]>=a)&(h[:,1]<a+600)
        if m.sum()<20: continue
        it=h[m]; k=sum(1 for d in D if d[3][0,1]<=a and d[3][-1,1]>=a+600 and ((d[3][:,1]>=a)&(d[3][:,1]<a+600)).sum()>20)
        res.setdefault(n,{}).setdefault(k,[]).append((it[-1,1]-it[0,1])/(it[-1,0]-it[0,0]))
import datetime as dt
for n,i,ne,h in D: print('%-22s %s env %s %s it %d-%d '%(n,i,ne,dt.datetime.utcfromtimestamp(h[0,1]+9*3600).strftime('%m/%d %H:%M'),h[0,0],h[-1,0]),{k:'%.2f s (n=%d, %.2f-%.2f)'%(np.median(v),len(v),min(v),max(v)) for k,v in sorted(res.get(n,{}).items())})
