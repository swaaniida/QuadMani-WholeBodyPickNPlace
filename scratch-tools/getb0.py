import wandb,sys
r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low') if r.name=='policy_files'][0]
for f in r.files():
    if f.name.split('/')[-1] in ('V3_400.pt','V3_600.pt','V2_1400.pt','flat_1600.pt','V2_600.pt'): f.download(root=sys.argv[1],replace=True)
