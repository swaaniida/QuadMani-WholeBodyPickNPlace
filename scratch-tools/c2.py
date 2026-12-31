import wandb,numpy as np
A=wandb.Api(timeout=40)
for path in ('as2rebot-low/cmp_C','as2piper-low/70N'):
    proj,key=path.split('/'); r=[x for x in A.runs('quadruped_capstone/'+proj) if x.name.startswith(key) or (key=='70N' and x.id=='l8onmp0b')][0]
    h=[x for x in r.scan_history(max_step=2200)]; ks=[k for k in h[100] if k.startswith('RewardWeighted/')]+['Loss/value_mixing_ratio','RewardTotal/leg_before_div100','EE/position_mean_m']
    m=lambda k,a:np.nanmean([x[k] for x in h[a-25:a+25] if isinstance(x.get(k),(int,float))] or [np.nan])
    T=[(k,[m(k,a) for a in (500,1000,1500,2100)]) for k in ks]
    print(r.name)
    for k,v in sorted(T,key=lambda t:-abs(t[1][3]-t[1][0]))[:13]: print('  %-40s'%k.replace('RewardWeighted/',''),' '.join('%8.4f'%z for z in v))
    for k in ('Loss/value_mixing_ratio','RewardTotal/leg_before_div100','EE/position_mean_m'): print('  **%-38s'%k,' '.join('%8.4f'%m(k,a) for a in (500,1000,1500,2100)))
