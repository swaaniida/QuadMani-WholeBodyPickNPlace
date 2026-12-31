import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/as2rebot-low'
want=['cmp_V_seed1','cmp_V2_seed1','diag_V1000_noarm']
runs={r.name:r for r in api.runs(P) if r.name in want}
def f(n): return n,{x['_step']:x for x in runs[n].scan_history(page_size=2000)}
H=dict(ThreadPoolExecutor(3).map(f,[n for n in want if n in runs]))
IT=[700,900,1000,1100,1200,1300,1400,1500,1600,1780]
def m(h,k,i,w=30):
    v=[h[j][k] for j in range(i-w,i+w+1) if j in h and isinstance(h[j].get(k),(int,float))]; return np.mean(v) if len(v)>10 else np.nan
for n,h in H.items():
    print('==',n,min(h),max(h)); ks=sorted({k for x in list(h.values())[-5:] for k in x if not k.startswith('_')})
    rows=[]
    for k in ks:
        v=[m(h,k,i) for i in IT]; a=np.array(v)
        if np.isnan(a).all(): continue
        rows.append((k,v))
    rew=[(k,v) for k,v in rows if 'eighted' in k or 'eward' in k]
    base=2 if n!='cmp_V2_seed1' else 2
    def d(v):
        z=[x for x in v[base:] if x==x]; return z[-1]-z[0] if z else 0
    for k,v in sorted(rew,key=lambda r:-abs(d(r[1])))[:16]: print('%-44s'%k[-44:],*['%8.3f'%x for x in v])
    for k,v in rows:
        if any(s in k.lower() for s in ('episode_length','terrain','level','curric','goal/','ratio')) : print('%-44s'%k[-44:],*['%8.3f'%x for x in v])
print(IT)
