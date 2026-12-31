import wandb,numpy as np
rs={r.name:r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low')}
K=['Posture/pitch_floor_deg','Posture/pitch_air_deg','RewardTotal/leg_before_div100','Reset/failures_per_1000_env_steps','Force/support_ratio']
def h(n): return list(rs[n].scan_history(keys=['_step']+K,page_size=2000)) if n in rs else []
for n,cs in (('cmp_V3_seed1',range(700,2001,100)),('cmp_V_seed1',(1100,1200,1300,1400)),('diag_V1000_lam',range(1100,2001,50))):
    x=h(n); print(n,rs[n].state if n in rs else None,x[-1]['_step'] if x else None)
    for c in cs:
        s=[a for a in x if abs(a['_step']-c)<=20]
        if len(s)>=20: print('  %5d'%c,*['%s %6.2f'%(k.split('/')[1][:14],np.nanmean([a[k] for a in s])) for k in K])
print([f.name for f in rs['policy_files'].files() if 'V3' in f.name or 'mix0' in f.name or 'flat' in f.name])
