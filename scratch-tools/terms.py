import wandb,numpy as np
rs={r.name:r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low')}
r=rs['cmp_V_seed1']; ks=[k for k in r.summary.keys() if isinstance(r.summary[k],(int,float)) and k.startswith(('RewardWeighted/leg','Posture','Policy','Update','Contact','Feet','Foot','Std','Noise'))]
print(len(ks)); 
def tab(n,cs,keys):
    h=[a for a in rs[n].history(samples=4000,pandas=False)] ; out=[]
    print('##',n,len(h))
    for k in keys:
        v=[]
        for c in cs:
            s=[a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))]; v.append(np.nanmean(s) if s else np.nan)
        if np.nanmax(np.abs(v))>0.004: print('  %-52s'%k,' '.join('%8.3f'%x for x in v))
tab('cmp_V_seed1',(400,600,800,1000,1200,1400,1600,1800),ks)
if 'cmp_V3_seed1' in rs: tab('cmp_V3_seed1',(200,300,400,500,600),ks)
