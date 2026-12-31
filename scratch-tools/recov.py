import wandb,numpy as np
r=wandb.Api(timeout=40).run('quadruped_capstone/as2rebot-low/u7u5qmcs'); H={h['_step']:h for h in r.scan_history(min_step=1975,max_step=2401)}
K={'floor':'Posture/pitch_floor_deg','air':'Posture/pitch_air_deg','leg':'RewardTotal/leg_before_div100','pitchcost':'RewardWeighted/leg/pitch_excess','height':'RewardWeighted/leg/base_height','yaw':'Tracking/yaw_rmse_rad_s','vx':'Tracking/vx_rmse_m_s','surr':'Loss/surrogate','vloss':'Loss/value_function','fail':'Reset/failures_per_1000_env_steps','inv':'Guard/invalid_robot_steps'}
C=list(range(2000,2400,50))+[2387]; print('last',max(H)); print('%-10s'%'',*['%7d'%c for c in C])
for n,k in K.items():
    w=12; print('%-10s'%n,*['%7.4f'%np.mean([H[i][k] for i in range(c-w,c+w+1) if i in H and H[i].get(k) is not None]) for c in C])
