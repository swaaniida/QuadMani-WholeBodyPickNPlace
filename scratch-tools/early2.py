import wandb,numpy as np,sys
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); K=['_step','Posture/pitch_floor_deg','Posture/pitch_air_deg','RewardTotal/leg_before_div100','Reset/failures_per_1000_env_steps','Tracking/yaw_rmse_rad_s']
end=int(sys.argv[1]); N=['final_seed1','cmp_HW2_seed1','cmp_V4_seed1','cmp_V4_seed2','cmp_HW2c_seed1']
def g(n):
    r=list(api.runs('quadruped_capstone/as2rebot-low',filters={'display_name':n}))
    return n,(list(r[0].scan_history(keys=K,max_step=end)) if r else [])
for n,H in ThreadPoolExecutor(4).map(g,N):
    print(n,'last',H[-1]['_step'] if H else None)
    for lab,k in (('floor',K[1]),('air',K[2]),('fail x1000',K[4]),):
        print('  %-5s'%lab,' '.join('%d:%.2f'%(a,np.mean(v)*(1000 if k==K[4] else 1)) for a in range(100,end,int(sys.argv[2])) if len(v:=[h[k] for h in H if a<=h['_step']<a+int(sys.argv[2])])>5))
