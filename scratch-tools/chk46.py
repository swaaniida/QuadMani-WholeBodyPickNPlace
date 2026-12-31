import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low/'
K={'floor':'Posture/pitch_floor_deg','air':'Posture/pitch_air_deg','leg':'RewardTotal/leg_before_div100','pcost':'RewardWeighted/leg/pitch_excess','yaw':'Tracking/yaw_rmse_rad_s','fail':'Reset/failures_per_1000_env_steps','ee':'EE/position_mean_m','inv':'Guard/invalid_robot_steps'}
def g(a):
    n,i,lo,hi=a; r=api.run(P+i); H={h['_step']:h for h in r.scan_history(min_step=lo,max_step=hi)}; return n,r.state,r.lastHistoryStep,H
J=[('HW2_old','u7u5qmcs',1775,1826),('HW2_late','u7u5qmcs',2370,2700),('critic','3k7r2m78',1775,2100)]
with ThreadPoolExecutor(3) as e: R=list(e.map(g,J))
def show(n,H,a,b):
    print('%-9s %d-%d n=%d'%(n,a,b,sum(a<=s<=b for s in H)),' '.join('%s %.3f'%(k,np.mean([h[v] for s,h in H.items() if a<=s<=b and h.get(v) is not None] or [np.nan])) for k,v in K.items()))
for n,s,l,H in R: print(n,s,l)
show('HW2',R[0][3],1775,1825); show('critic',R[2][3],1775,1825)
show('HW2',R[1][3],2376,2399); m=max(R[1][3]); show('HW2',R[1][3],2426,m); show('HW2',R[1][3],m-15,m)
m=max(R[2][3]); show('critic',R[2][3],m-25,m)
