import wandb,json
for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low',filters={'display_name':{'$in':['cmp_V4_seed1','cmp_V4_seed2']}}): print(r.name,r.id,json.dumps(r.config['options'],sort_keys=True))
