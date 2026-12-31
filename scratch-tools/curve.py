import wandb,numpy as np,json,sys
api=wandb.Api(timeout=40); rs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low')}; o={}
for n in ('cmp_V_seed1','cmp_V3_seed1','diag_V3k_critic','cmp_V4_seed1','cmp_V5_seed1'):
    h=rs[n].history(samples=8000,pandas=False); last=max(a['_step'] for a in h)
    f=lambda k,c:[a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))]
    o[n]={c:[round(float(np.mean(f(k,c))),2) for k in ('Posture/pitch_floor_deg','Posture/pitch_air_deg')] for c in range(100,last+26,100) if len(f('Posture/pitch_floor_deg',c))>10}
    print(n,rs[n].state,last,o[n])
json.dump(o,open(sys.argv[1],'w'))
