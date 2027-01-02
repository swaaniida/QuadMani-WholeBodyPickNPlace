import wandb,sys
r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low') if r.name=='policy_files'][0]
for f in r.files():
    if f.name.split('/')[-1] in sys.argv[2:]: f.download(root=sys.argv[1],replace=True)
