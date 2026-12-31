import wandb,sys,numpy as np
n,C=sys.argv[1],[int(c) for c in sys.argv[2].split(',')]; r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low',filters={'display_name':n})][0]
K=['Posture/pitch_floor_deg','Posture/pitch_air_deg','Reset/failures_per_1000_env_steps']; h=list(r.scan_history(keys=['_step']+K,min_step=min(C)-26,max_step=max(C)+26,page_size=2000)); print(n,r.state,'last',r.lastHistoryStep)
for k in K: print('  ',k.split('/')[1][:16],*['%d:%.2f(%d)'%(c,np.mean(v),len(v)) for c in C for v in [[a[k] for a in h if abs(a['_step']-c)<=25]] if v])
