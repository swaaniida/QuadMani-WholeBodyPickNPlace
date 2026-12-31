import wandb
api=wandb.Api(timeout=60)
for r in api.runs('quadruped_capstone/as2rebot-low'):
    for f in r.files(per_page=500):
        if f.name.startswith('policy_files') and any(f.name.endswith(x) for x in ('/V_400.pt','/V_1000.pt','/V_1400.pt','/V_1600.pt','/V2_1000.pt')): print(r.name,f.name,f.size); f.download(root='.',exist_ok=True)
