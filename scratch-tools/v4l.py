import wandb,numpy as np
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}
for n,C in (('cmp_V4_seed1',range(2500,20001,100)),('cmp_V5_seed1',range(500,2700,100))):
    h=rs[n].history(samples=9000,pandas=False); print(n,rs[n].state,max(a['_step'] for a in h))
    for k in ('Posture/pitch_floor_deg','Posture/pitch_air_deg','Reset/failures_per_1000_env_steps'): print('  ',k[8:],*['%d:%.2f'%(c,np.mean(v)) for c in C for v in [[a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))]] if v])
