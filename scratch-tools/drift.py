import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
C=[1200,1700,2200,2700,3200,3400,3600]
def g(a):
    n,lo,hi=a; r=list(api.runs(P,filters={'display_name':n}))[0]; return n,r.lastHistoryStep,list(r.scan_history(min_step=lo,max_step=hi))
J=[(n,c-25,c+26) for n in ('cmp_HW2_seed1','cmp_V4_seed1') for c in C]
with ThreadPoolExecutor(8) as e: R=list(e.map(g,J))
print('last',R[0][1]); D={(n,c):h for (n,_,h),c in zip(R,C*2)}
def m(n,c,k): v=[h[k] for h in D[n,c] if isinstance(h.get(k),(int,float))]; return np.mean(v) if v else np.nan
K=sorted(k for k in D['cmp_HW2_seed1',3600][0] if k.startswith(('RewardWeighted/leg/','RewardTotal/','Posture/','Reset/failures','Tracking/','Policy/leg','Policy/arm','Force/F','Loss/v','Curr','Terrain','Schedule')))
for k in K:
    a=[m('cmp_HW2_seed1',c,k) for c in C]; b=[m('cmp_V4_seed1',c,k) for c in C]
    if max(map(abs,a+b))>.003: print('%-34s'%k[-34:],' '.join('%7.3f'%x for x in a),' | ',' '.join('%7.3f'%x for x in b))
