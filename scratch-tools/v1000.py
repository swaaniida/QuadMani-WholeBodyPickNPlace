import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/as2rebot-low'
R={r.name:r for r in api.runs(P) if r.name in('cmp_V_seed1','cmp_B0hf10_seed1')}
H=dict(ThreadPoolExecutor(2).map(lambda n:(n,list(R[n].scan_history(page_size=1000))),R))
want=['vx_mean','vx_rmse','yaw_rmse','failures_per_1000','J2_limit_share','mean_episode_length','support_ratio','Posture/','Guard/invalid_share']
for n,h in H.items():
    d={x['_step']:x for x in h}; m=max(d); print('==',n,'last',m)
    ks=sorted({k for x in h for k in x if any(w in k for w in want) and not k.startswith('mideval')})
    for k in ks:
        o=[]
        for c in (700,min(1000,m)):
            q=[d[i][k] for i in range(c-25,c+26) if i in d and isinstance(d[i].get(k),(int,float))]; o.append(np.mean(q) if q else np.nan)
        print('%-44s %8.3f %8.3f'%(k,*o))
