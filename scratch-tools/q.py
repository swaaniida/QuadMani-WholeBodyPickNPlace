import wandb,numpy as np,concurrent.futures as cf
api=wandb.Api(timeout=40); ids=['gdr8lou4','l8onmp0b']
ks=['RewardTotal/leg_before_div100','Tracking/vx_rmse_m_s','Tracking/yaw_rmse_rad_s','EE/position_mean_m']
def g(a):
    i,lo,hi=a; r=api.run('quadruped_capstone/as2piper-low/'+i); return a,[x for x in r.scan_history(keys=['_step']+ks,min_step=lo,max_step=hi)]
jobs=[(i,lo,lo+100) for i in ids for lo in (500,1000,1500,2000,3000,4000,4850,5050,5300,6000,7000,8500,9850,10050,10300,11000,12000,14000,16000,20000,28000,44800)]
with cf.ThreadPoolExecutor(8) as ex: out=dict(ex.map(g,jobs))
for i in ids:
    print(i); 
    for (j,lo,hi) in jobs:
        if j==i:
            x=out[(j,lo,hi)]; print('%6d'%lo,*['%8.4f'%np.mean([q[k] for q in x]) if x else '-' for k in ks],len(x))
