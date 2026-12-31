import wandb,json
r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low') if r.name=='cmp_V4_seed1'][0]
def walk(d,p=''):
    for k,v in d.items():
        if isinstance(v,dict): walk(v,p+k+'.')
        elif any(s in p+k for s in ('goal_ee','leg_box','floor','sphere','argv','args','traj','hold')): print(p+k,'=',str(v)[:300])
walk(dict(r.config))
