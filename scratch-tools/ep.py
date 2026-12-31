import wandb,numpy as np
for n in ('cmp_V4_seed1','cmp_V4_seed2'):
    r=wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low',filters={'display_name':n})[0]; h=list(r.scan_history(keys=['_step','Train/mean_episode_length','Force/support_ratio'],min_step=95,max_step=215,page_size=500))
    print(n,r.state,'last',r.lastHistoryStep,{c:[round(float(np.mean([x[k] for x in h if abs(x['_step']-c)<=5])),2) for k in ('Train/mean_episode_length','Force/support_ratio')] for c in (100,125,150,175,200) if any(abs(x['_step']-c)<=5 for x in h)})
