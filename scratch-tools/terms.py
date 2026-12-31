import wandb,sys,numpy as np,pickle
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'; C=[1000,1400,1800,2000,2200]
def g(n):
    r=list(api.runs(P,filters={'display_name':n}))[0]; return r.lastHistoryStep,{c:[h for h in r.scan_history(min_step=c-25,max_step=c+26)] for c in C}
N=['cmp_HW2_seed1','cmp_V4_seed1']
with ThreadPoolExecutor(2) as e: R=dict(zip(N,e.map(g,N)))
pickle.dump(R,open(sys.argv[1],'wb'))
def m(n,k,c):
    v=[h[k] for h in R[n][1][c] if isinstance(h.get(k),(int,float))]; return np.mean(v) if v else np.nan
keys=[k for k in R[N[0]][1][2000][0] if k in R[N[1]][1][2000][0]]
print('last',R[N[0]][0])
for pre in ('RewardWeighted/leg/','RewardWeighted/arm/','RewardTotal/','Posture/','Arm/','EE/','Force/','Loss/','Policy/','Command','Tracking/'):
    for k in sorted(x for x in keys if x.startswith(pre)):
        a=[m(N[0],k,c) for c in C]; b=[m(N[1],k,c) for c in C]
        if pre!='RewardWeighted/leg/' or max(map(abs,a+b))>.003: print('%-46s'%k[-46:],' '.join('%8.4f'%x for x in a),' | ',' '.join('%8.4f'%x for x in b))
