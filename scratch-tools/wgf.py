import wandb,sys,os,shutil
S=sys.argv[1]; api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
runs=list(api.runs(P)); hit=None
for r in runs:
    fs=[f for f in r.files() if f.name.endswith('WG_50000.pt')]
    if fs: hit=r; fs[0].download(root=S+'/wgfinal',replace=True); print('file',fs[0].name,'in',r.name,r.id); break
for r in runs:
    if r.name in ('cmp_WG_seed1','cmp_B0rough_seed1'):
        s=r.summary; print(r.name,r.id,r.state,'it',s.get('iteration'))
        for k in sorted(s.keys()):
            if k.startswith('mideval') and '50000' in k: print('  ',k,s[k])
