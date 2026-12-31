import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/as2rebot-low'
R={r.name:r for r in api.runs(P) if r.name in('cmp_V_seed1','cmp_B0hf10_seed1')}
def get(n): return n,list(R[n].scan_history(page_size=1000))
H=dict(ThreadPoolExecutor(2).map(get,R))
B=[(100,130),(200,230),(300,330),(400,430),(500,530),(600,630),(680,740)]
for n,h in H.items():
    d={x['_step']:x for x in h}; print('=====',n,'last',max(d)); print('%-46s'%'',*['%8d'%b[0] for b in B])
    ks=sorted({k for x in h for k,v in x.items() if isinstance(v,(int,float))})
    for k in ks:
        l=k.lower()
        if not(l.startswith('rewardweighted/leg/') or l.startswith('posture/') or 'limit' in l or l.startswith('ee/') or l in('loss/value_mixing_ratio','train/mean_reward') or l.startswith('arm')): continue
        v=[]
        for a,b in B:
            q=[d[i][k] for i in range(a,b) if i in d and isinstance(d[i].get(k),(int,float))]; v.append(np.mean(q) if q else np.nan)
        if k.startswith('RewardWeighted') and np.nanmax(np.abs(v))<.02: continue
        print('%-46s'%k[-46:],*['%8.3f'%x for x in v])
