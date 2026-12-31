import wandb,numpy as np
api=wandb.Api(timeout=40); r=list(api.runs('quadruped_capstone/as2rebot-low',filters={'display_name':'cmp_HW2c_seed1'}))[0]
H=list(r.scan_history(min_step=5700,max_step=7000)); hk=[k for k in H[0] if 'height' in k.lower() and 'ostur' in k]
K={'floor':'Posture/pitch_floor_deg','air':'Posture/pitch_air_deg','leg':'RewardTotal/leg_before_div100','pc':'RewardWeighted/leg/pitch_excess','yaw':'Tracking/yaw_rmse_rad_s','vx':'Tracking/vx_rmse_m_s','fail':'Reset/failures_per_1000_env_steps','ee':'EE/position_mean_m','inv':'Guard/invalid_robot_steps',**{k.split('/')[-1][:18]:k for k in hk}}
print('last',H[-1]['_step'],r.state)
for a in list(range(5700,6000,100))+list(range(6000,7000,50)):
    w=100 if a<6000 else 50; Q=[h for h in H if a<=h['_step']<a+w]
    if len(Q)<8: continue
    m={k:np.mean([h[v] for h in Q if h.get(v) is not None] or [np.nan]) for k,v in K.items()}; print(a,len(Q),'leg-pc %.3f'%(m['leg']-m['pc']),' '.join('%s %.3f'%x for x in m.items() if x[0] not in('leg','pc')))
