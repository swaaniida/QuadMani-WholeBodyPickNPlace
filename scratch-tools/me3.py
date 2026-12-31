import wandb,numpy as np
api=wandb.Api(timeout=60)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    if 'mideval' not in r.name or 'delay0' not in r.name or not('V_seed1' in r.name or 'B0hf10' in r.name): continue
    h=list(r.scan_history(page_size=1000)); x=h[-1]
    print('==',r.name,x.get('_step'),len(h)); ks=[k for k in x if isinstance(x[k],(int,float)) and not k.startswith('_')]
    print(len(ks),sorted(ks)[:12])
    for g in('air','floor'):
        for m in('pitch','position','height','fall','vx','yaw'):
            q=[round(x[k],3) for k in sorted(ks) if g in k and m in k.lower() and 'back' not in k]
            if q: print(g,m,'mean %.3f'%np.mean(q),q)
