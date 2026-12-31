import wandb
r=[r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low') if r.name=='policy_files'][0]
f=sorted((x.name,x.size) for x in r.files()); print(len(f),sum(s for _,s in f)//2**20,'MB'); print([n for n,_ in f if n.endswith('.pt')])
