import wandb,numpy as np,concurrent.futures as cf
api=wandb.Api(timeout=60)
N={'P70':('as2piper-low','l8onmp0b'),'P200':('as2piper-low','gdr8lou4')}
for x in api.runs('quadruped_capstone/as2rebot-low'):
    for t,n in (('cmp_B0_seed1','B0'),('cmp_C_seed1','C'),('cmp_B0rough_seed1','rough'),('cmp_B0hf_seed1','hf')):
        if x.name.startswith(t) and 'mideval' not in x.name: N[n]=('as2rebot-low',x.id)
def f(a):
    r=api.run('quadruped_capstone/%s/%s'%a[1]); return a[0],list(r.scan_history(max_step=1100,page_size=1200)),r.state
with cf.ThreadPoolExecutor(6) as ex: D=list(ex.map(f,N.items()))
h=D[0][1]; ks=[k for k in D[-1][1][5] if k.startswith('Force')]; print('Force keys',ks)
def m(h,k,i,w=8):
    v=[x[k] for x in h if abs(x['_step']-i)<=w and isinstance(x.get(k),(int,float))]; return np.mean(v) if v else np.nan
for k in ks+['RewardRaw/leg/feet_height','Tracking/yaw_rmse_rad_s','Reset/failures_per_1000_env_steps','Train/mean_episode_length','RewardTotal/leg_before_div100','EE/position_mean_m']:
    print('\n'+k)
    for n,h,s in D: print('  %-6s'%n,*['%9.4f'%m(h,k,i) for i in (50,100,150,200,250,300,350,400,500,700,1000)])
print({n:(s,h[-1]['_step'] if h else None) for n,h,s in D})
