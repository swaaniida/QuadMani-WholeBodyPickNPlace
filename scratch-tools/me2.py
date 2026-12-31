import wandb,numpy as np
api=wandb.Api(timeout=60)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    if r.name not in('cmp_V_seed1','cmp_B0hf10_seed1'): continue
    h=list(r.scan_history(page_size=1000)); rows=[x for x in h if any(k.startswith('mideval') and x[k] is not None for k in x)]
    x=rows[-1]; print('==',r.name,x['_step'], len(rows))
    ks=[k for k in sorted(x) if k.startswith('mideval') and x[k] is not None and 'delay0' in k]
    print(len(ks), ks[:3])
    for g in('air','floor'):
        for m in('pitch','position','height','fall','vx'):
            q={k:round(x[k],4) for k in ks if g in k and m in k.lower() and 'back' not in k and isinstance(x[k],(int,float))}
            if q: print(g,m,'mean %.4f'%np.mean(list(q.values())),list(q.values()))
