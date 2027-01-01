import wandb
api=wandb.Api(timeout=40)
for p in ('rlmgh3ze','xsfwg18q'):
    r=api.run('quadruped_capstone/as2piper-low/'+p); f=sorted(x.name for x in r.files() if x.name.endswith('.pt')); print(p,r.state,len(f),f[-14:])
