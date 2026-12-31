import wandb,numpy as np
api=wandb.Api(timeout=40); r=[x for x in api.runs('quadruped_capstone/as2rebot-low') if x.name=='cmp_V3_seed1'][0]; h=r.history(samples=8000,pandas=False)
C=list(range(800,1700,100)); last=max(a['_step'] for a in h); print('last',last)
def row(k): return [np.mean([a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))] or [np.nan]) for c in C]
print('%-44s'%'iteration',*['%7d'%c for c in C])
for k in ('Posture/pitch_floor_deg','Posture/pitch_air_deg','RewardTotal/leg_before_div100'): print('%-44s'%k,*['%7.2f'%v for v in row(k)])
ks=sorted(k for k in r.summary.keys() if k.startswith('RewardWeighted/leg/')); T=[(k,row(k)) for k in ks]
for k,v in sorted(T,key=lambda t:-abs(t[1][7]-t[1][3]) if np.isfinite(t[1][7]) else 0)[:9]: print('%-44s'%k,*['%7.3f'%q for q in v])
