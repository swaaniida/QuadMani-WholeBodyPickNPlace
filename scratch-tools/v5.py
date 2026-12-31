import wandb,numpy as np
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}
K=['Posture/pitch_floor_deg','Posture/pitch_air_deg','Force/support_ratio','Train/mean_episode_length','Reset/failures_per_1000_env_steps']
for n,C in (('cmp_V4_seed1',(100,150,200,300,400,2000,2100,2200)),('cmp_V5_seed1',(100,150,200,300,400,500))):
    h=rs[n].history(samples=8000,pandas=False); print(n,rs[n].state,max(a['_step'] for a in h))
    for k in K:
        print('  %-36s'%k,*['%d:%.2f'%(c,np.mean(v)) for c in C for v in [[a[k] for a in h if abs(a['_step']-c)<=10 and isinstance(a.get(k),(int,float))]] if v])
