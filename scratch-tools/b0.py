import wandb,numpy as np
api=wandb.Api(timeout=50)
r=[x for x in api.runs('quadruped_capstone/as2rebot-low') if x.name.startswith('cmp_B0_seed1')][0]
K=['Tracking/yaw_rmse_rad_s','RewardTotal/leg_before_div100','Reset/failures_per_1000_env_steps','EE/position_mean_m','RewardRaw/leg/feet_height']
h=list(r.scan_history(min_step=2900,page_size=2500))
print(len(h),r.state)
for i in range(3000,5000,100):
    w=[x for x in h if i<=x['_step']<i+100]
    if w: print(i,*['%9.4f'%np.mean([x[k] for x in w if isinstance(x.get(k),(int,float))] or [np.nan]) for k in K])
