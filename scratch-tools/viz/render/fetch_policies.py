import wandb,sys,hashlib,os
r=wandb.Api(timeout=40).run('quadruped_capstone/as2rebot-low/4twnnkpj'); d=sys.argv[1]
for f in r.files():
    if f.name.endswith('.pt'): p=f.download(root=d,replace=True).name; print(f.name,hashlib.sha256(open(p,'rb').read()).hexdigest()[:16],os.path.getsize(p))
