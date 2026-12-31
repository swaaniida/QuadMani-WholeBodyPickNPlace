import wandb,sys,numpy as np
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}
fs=sorted(f.name for f in rs['policy_files'].files()); print([f for f in fs if f.endswith('.pt')])
keys=['Posture/pitch_floor_deg','Posture/pitch_air_deg','RewardTotal/leg_before_div100']
for n in ('cmp_B0hf10_seed1','cmp_V_seed1','cmp_C_seed1','cmp_B0_seed1'):
    if n not in rs: print('no',n); continue
    h=rs[n].history(samples=6000,keys=keys,pandas=False); it=np.array([x['_step'] for x in h]); 
    print(n,rs[n].state,it.max(),{k:h[-1].get(k) is not None for k in keys})
    for c in (200,400,600,700,800,900,975,1200,1600):
        s=[x for x in h if abs(x['_step']-c)<=25]
        if s: print('  ',c,*['%7.2f'%np.mean([x[k] for x in s]) for k in keys])
for f in rs['policy_files'].files():
    if 'B0hf10' in f.name and f.name.endswith('.pt'): print('get',f.name); f.download(root=sys.argv[1],replace=True)
