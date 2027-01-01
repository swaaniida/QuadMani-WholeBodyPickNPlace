import wandb,datetime as D,numpy as np
from concurrent.futures import ThreadPoolExecutor as P
api=wandb.Api(timeout=40); K=D.timezone(D.timedelta(hours=9)); W=('final_seed1','final2_seed1','cmp_HW2c_seed1')
runs=[r for r in api.runs('quadruped_capstone/as2rebot-low',per_page=60) if r.name in W]
def f(r):
    s=r.history(stream='systemMetrics',samples=500,pandas=False); return r.name,s
for n,s in P(3).map(f,runs):
    t=np.array([x['_timestamp'] for x in s],float); ks=sorted({k for x in s for k in x if any(w in k.lower() for w in('cpu','mem','thread','clock','power','temp','disk.in','gpu.0.gpu'))})
    print('##',n,len(s)); b=((t-t[0])//14400).astype(int)
    for k in ks:
        v=np.array([x.get(k,np.nan) if isinstance(x.get(k,np.nan),(int,float)) else np.nan for x in s],float)
        if np.isfinite(v).sum()<10: continue
        print('%-42s'%k[:42],' '.join('%9.1f'%np.nanmean(v[b==i]) if np.isfinite(v[b==i]).any() else '        -' for i in range(b.max()+1))[:150])
