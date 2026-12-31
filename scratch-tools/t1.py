import wandb,numpy as np
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
for n,a,b in (('cmp_HW2c_seed1',4700,4800),('cmp_HW2c_seed1',4840,5100),('cmp_HW2_seed1',1000,1200)):
    r=list(api.runs(P,filters={'display_name':n}))[0]; H=[h for h in r.scan_history(min_step=a,max_step=b)]
    t=np.array([h['_timestamp'] for h in H]); d=np.diff(t); ks=[k for k in H[0] if 'time' in k.lower() and not k.startswith('_')]
    print(n,a,b,'last',r.lastHistoryStep,'n',len(H),'wall mean %.2f med %.2f'%(d.mean(),np.median(d)),{k:round(float(np.median([h[k] for h in H if h.get(k) is not None])),2) for k in ks})
