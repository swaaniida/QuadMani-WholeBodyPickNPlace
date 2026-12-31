import wandb,numpy as np,sys
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); names=['cmp_V_seed1','cmp_V2_seed1','diag_V1400_lr','diag_V1000_mix0','diag_V1000_mirror']
R={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low') if r.name in names}
H=dict(ThreadPoolExecutor(5).map(lambda n:(n,{x['_step']:x for x in R[n].scan_history(page_size=2000)}),R))
ks=[k for k in {k for x in list(H['cmp_V_seed1'].values())[-3:] for k in x}]
def find(*w): return next((k for k in sorted(ks) if all(s in k for s in w)),None)
K=[('leg',find('RewardTotal/leg')),('arm',find('RewardTotal/arm')),('pFl',find('Posture/pitch_floor')),('pAir',find('Posture/pitch_air')),('J2fl',find('Arm','floor') if find('Arm','floor') else find('J2','floor')),('roll',find('RewardRaw/leg/roll')),('coll',find('RewardWeighted/leg/collision')),('vloss','Loss/value_function'),('surr','Loss/surrogate')]
print(K); print(sorted(k for k in ks if 'floor' in k)[:20])
for n in names:
    if n not in H: continue
    h=H[n]; last=max(h); print('==',n,min(h),last,R[n].state)
    its=[i for i in range(1050,2050,50) if min(h)+20<=i<=last]
    for i in its:
        print(i,*['%s %.4f'%(a,np.mean([h[j][k] for j in range(i-25,i+26) if j in h and isinstance(h[j].get(k),(int,float))] or [np.nan])) for a,k in K])
