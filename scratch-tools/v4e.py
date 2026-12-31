import wandb,numpy as np
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}
for n in ('cmp_V3_seed1','cmp_V4_seed1','cmp_V4b_seed1'):
    if n not in rs: continue
    h=rs[n].history(samples=8000,pandas=False); print(n,rs[n].state,max([a['_step'] for a in h] or [0]))
    for k in ('Force/support_ratio','Train/mean_episode_length','Posture/pitch_floor_deg','Posture/pitch_air_deg'): print('  %-28s'%k,*['%7.2f'%np.mean([a[k] for a in h if abs(a['_step']-c)<=5 and isinstance(a.get(k),(int,float))] or [np.nan]) for c in (60,90,120,150,175,200,1700,1750)])
