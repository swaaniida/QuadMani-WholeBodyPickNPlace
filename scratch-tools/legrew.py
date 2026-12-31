import wandb,sys,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'; C=[int(c) for c in sys.argv[2].split(',')]
names=sys.argv[1].split(',')
def g(n):
    r=list(api.runs(P,filters={'display_name':n}))[0]; k=[x for x in r.summary.keys() if x in ('Train/mean_leg_reward','Train/mean_reward','Episode_rew/rew_pitch_excess','RewardWeighted/leg/pitch_excess','Reward/leg_total') or 'leg' in x.lower() and 'total' in x.lower() or 'mean_reward' in x or 'J2' in x or 'j2' in x]
    return n,k,{c:[h for h in r.scan_history(min_step=c-25,max_step=c+26)] for c in C}
with ThreadPoolExecutor(4) as e:
    for n,k,h in e.map(g,names):
        print(n)
        for x in k+['RewardWeighted/leg/pitch_excess']: 
            try: print('  ',x,{c:(round(float(np.mean([y[x] for y in h[c] if y.get(x) is not None])),4),len(h[c])) for c in C})
            except Exception as er: print('  ',x,er)
