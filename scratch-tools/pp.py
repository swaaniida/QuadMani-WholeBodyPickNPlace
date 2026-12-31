import wandb,numpy as np
api=wandb.Api(timeout=40)
for r in api.runs('quadruped_capstone/as2piper-low'):
    s=r.summary; print(r.id,r.name[:46].ljust(46),r.state,'steps',s.get('_step'),str(r.created_at)[:16])
