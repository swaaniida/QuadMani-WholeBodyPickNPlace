import wandb
api=wandb.Api(timeout=60)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    for f in r.files(per_page=500):
        if 'V_stand_floor' in f.name: print(r.name,f.name,f.size); f.download(root='.',exist_ok=True)
