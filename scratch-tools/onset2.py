import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/'
R={r.name:r for r in api.runs(P+'as2rebot-low') if r.name in ('cmp_V_seed1','cmp_V2_seed1','cmp_B0_seed1','cmp_C_seed1')}
R['PiPER70']=api.run(P+'as2piper-low/l8onmp0b')
def f(n): return n,{x['_step']:x for x in R[n].scan_history(page_size=2000)}
H=dict(ThreadPoolExecutor(5).map(f,R))
IT=[300,500,700,1000,1200,1400,1600,1780,2500,3500]
def m(h,k,i,w=30):
    v=[h[j][k] for j in range(i-w,i+w+1) if j in h and isinstance(h[j].get(k),(int,float))]; return np.mean(v) if len(v)>10 else np.nan
for n in ('cmp_V_seed1','cmp_V2_seed1','cmp_B0_seed1','cmp_C_seed1','PiPER70'):
    h=H[n]; ks=sorted({k for x in list(h.values())[:40] for k in x}); w=[k for k in ks if k.startswith('RewardWeighted/leg')]
    print('==',n)
    if not w: print([k for k in ks if any(s in k.lower() for s in ('collision','roll','hip','track'))][:20]); w=[k for k in ks if any(s in k.lower() for s in ('collision','roll','hip_pos','tracking','walking'))]
    T=[(k,[m(h,k,i) for i in IT]) for k in w]
    def sp(v): z=[x for x in v[3:] if x==x]; return max(z)-min(z) if z else 0
    for k,v in sorted(T,key=lambda r:-sp(r[1]))[:11]: print('%-34s'%k.split('/')[-1][:34],*['%8.3f'%x for x in v])
print(IT)
