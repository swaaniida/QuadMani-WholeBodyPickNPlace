import wandb,numpy as np
api=wandb.Api(timeout=40)
for p,n,cs in (('as2piper-low','l8onmp0b',(400,600,1000,1400,1800)),('as2piper-low','gdr8lou4',(400,600,1000,1400,1800)),('as2rebot-low','cmp_B0hf10_seed1',(400,600,975)),('as2rebot-low','cmp_V_seed1',(400,600,1000,1400,1800)),('as2rebot-low','cmp_V3_seed1',(400,600,900))):
    r=[x for x in api.runs('quadruped_capstone/'+p) if n in (x.id,x.name)][0]
    ks=[k for k in r.summary.keys() if isinstance(r.summary[k],(int,float)) and any(t in k for t in ('contacts_z','stand_no','stand_feet','feet_contact_forces','feet_jerk','foot_contacts'))]
    h=r.history(samples=4000,pandas=False); print('##',r.name,ks[:0])
    for k in ks: print('  %-58s'%k,' '.join('%8.4f'%np.mean([a[k] for a in h if abs(a['_step']-c)<=25 and isinstance(a.get(k),(int,float))] or [np.nan]) for c in cs))
