import wandb,numpy as np
api=wandb.Api(timeout=40); r=[x for x in api.runs('quadruped_capstone/as2rebot-low') if x.name=='cmp_V3_seed1'][0]; h=r.history(samples=8000,pandas=False); print('last',max(a['_step'] for a in h))
