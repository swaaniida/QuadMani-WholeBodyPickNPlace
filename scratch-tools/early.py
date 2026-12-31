import wandb,numpy as np
api=wandb.Api(timeout=40); r=[x for x in api.runs('quadruped_capstone/as2rebot-low') if x.name=='cmp_V3_seed1'][0]; h=r.history(samples=8000,pandas=False)
K=['Posture/pitch_floor_deg','Posture/pitch_air_deg','RewardRaw/leg/pitch_excess','RewardWeighted/leg/pitch_excess','RewardWeighted/leg/roll','RewardTotal/leg_before_div100','Train/mean_episode_length']
for k in K: print('%-36s'%k,*['%8.3f'%np.mean([a[k] for a in h if c<=a['_step']<c+10 and isinstance(a.get(k),(int,float))] or [np.nan]) for c in (0,20,50,100,150,200,300,400,500)])
