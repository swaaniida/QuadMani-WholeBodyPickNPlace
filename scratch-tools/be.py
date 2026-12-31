import wandb
api=wandb.Api(timeout=50)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    if r.name.startswith('mideval_cmp_B0_seed1'):
        h=list(r.scan_history()); ks=sorted({k for x in h for k in x}); 
        if 'delay0' in r.name: print(ks[:400:9])
        for k in ks:
            if any(k.startswith(p) or ('/'+p) in k for p in ('stand/floor','stand/air','forward_0.4/','forward_0.8/floor','turn_0.6/')) and any(t in k for t in ('pitch','fall','vx','yaw','contact','height','ee')):
                print(r.name[-7:],k.ljust(48),*[ '%8.3f'%x[k] if isinstance(x.get(k),(int,float)) else '   -' for x in h])
