import wandb,numpy as np
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}
C=[1000,1100,1200,1300,1400,1500,1600]
for n in ('cmp_V3_seed1','cmp_V4_seed1','diag_V3k_n48','diag_V3k_critic'):
    h=rs[n].history(samples=8000,pandas=False); print(n,rs[n].state,max([a['_step'] for a in h] or [0]))
    for k in ('Posture/pitch_floor_deg','Posture/pitch_air_deg'): print('  %-26s'%k,*['%6.2f'%np.mean([a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))] or [np.nan]) for c in C])
