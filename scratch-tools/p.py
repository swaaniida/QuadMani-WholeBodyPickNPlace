import wandb,numpy as np,concurrent.futures as cf
api=wandb.Api(timeout=40); rs=list(api.runs('quadruped_capstone/as2piper-low',per_page=50))
rs=[r for r in rs if (r.summary.get('_step') or 0)>4000]
print(len(rs),'runs >4000 steps'); 
def f(r):
    try:
        h=r.history(samples=1500,pandas=False); return r,h
    except Exception as e: return r,str(e)[:80]
with cf.ThreadPoolExecutor(6) as ex: out=list(ex.map(f,rs[:14]))
marks=[250,500,1000,2000,3000,5000,7000,10000,12000,15000,20000,28000,40000,44900]
for r,h in out:
    print('\n##',r.name,r.id,r.state,'step',r.summary.get('_step'))
    if isinstance(h,str) or not h: print(h if isinstance(h,str) else 'empty'); continue
    ks={k for x in h for k in x}
    for k in [k for k in ('Train/mean_reward','Train/mean_episode_length','RewardTotal/leg_before_div100','Episode_metric/metric_tracking_ee_world','Episode_rew/rew_tracking_lin_vel_max','Episode_rew/rew_tracking_ang_vel','Policy/leg_mean_noise_std','EE/position_mean_m') if k in ks]:
        s=np.array([(x['_step'],x[k]) for x in h if isinstance(x.get(k),(int,float))],float)
        row=[]
        for m in marks:
            w=s[np.abs(s[:,0]-m)<=max(60,m*.02)] if len(s) else []
            row.append('%7.3g'%w[:,1].mean() if len(w) else '      -')
        print(k[-26:].ljust(27),*row)
print('marks',marks)
