import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
K={'floor':'Posture/pitch_floor_deg','air':'Posture/pitch_air_deg','leg':'RewardTotal/leg_before_div100','pcost':'RewardWeighted/leg/pitch_excess','yaw':'Tracking/yaw_rmse_rad_s','vx':'Tracking/vx_rmse_m_s','fail':'Reset/failures_per_1000_env_steps','ee':'EE/position_mean_m','inv':'Guard/invalid_robot_steps'}
def g(a):
    n,c=a; r=list(api.runs(P,filters={'display_name':n}))[0]; H=list(r.scan_history(min_step=c-25,max_step=c+26))
    m={k:np.mean([h[v] for h in H if h.get(v) is not None] or [np.nan]) for k,v in K.items()}
    return '%-18s %d last %s n=%d '%(n,c,r.lastHistoryStep,len(H))+' '.join('%s %.3f'%x for x in m.items())+' | leg-pcost %.3f'%(m['leg']-m['pcost'])
J=[('cmp_V4_seed1',5970),('diag_V4_delay6k',6050),('diag_V4_delay6k',6300),('diag_V4_delay6k',6600),('cmp_V4d6k_seed1',8000),('diag_HW2k_delay',2650),('diag_HW2k_delay',2900),('cmp_HW2c_seed1',3090)]
with ThreadPoolExecutor(8) as e: print('\n'.join(e.map(g,J)))
