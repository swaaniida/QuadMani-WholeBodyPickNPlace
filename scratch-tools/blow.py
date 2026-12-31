import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/'
R={'B0rough':P+'as2rebot-low/5xnm8sgt','P70':P+'as2piper-low/l8onmp0b','P200':P+'as2piper-low/gdr8lou4'}
for r in api.runs(P+'as2rebot-low'):
    if r.name in('cmp_B0_seed1','cmp_B0hf10_seed1'): R[r.name]=P+'as2rebot-low/'+r.id
def get(kv):
    r=api.run(kv[1]); h=[x for x in r.scan_history(max_step=720,page_size=720)] if kv[0]!='x' else []
    return kv[0],h
H=dict(ThreadPoolExecutor(5).map(get,R.items()))
h=H['B0rough']; ks=sorted({k for x in h for k,v in x.items() if isinstance(v,(int,float))}); it=np.arange(len(h))
print({k:len(v) for k,v in H.items()})
def col(h,k): return np.array([x.get(k) if isinstance(x.get(k),(int,float)) else np.nan for x in h],float)
ch=[]
for k in ks:
    v=col(h,k); a=v[280:340]; b=v[560:620]
    if np.isfinite(a).sum()>20 and np.isfinite(b).sum()>20: ch.append((abs(np.nanmean(b)-np.nanmean(a))/(np.nanstd(a)+1e-9),k,np.nanmean(a),np.nanmean(b)))
print('--- largest changes 280-340 -> 560-620')
for z,k,a,b in sorted(ch,reverse=True)[:38]: print('%8.1f %-58s %10.4f %10.4f'%(z,k[:58],a,b))
sel=[k for k in ks if any(s in k.lower() for s in('force/','loss/','std','grad','kl','torque'))][:26]
print('--- time course B0rough')
for k in sel: 
    v=col(h,k); print('%-46s'%k[:46],' '.join('%9.3g'%np.nanmean(v[i:i+20]) if np.isfinite(v[i:i+20]).any() else '      nan' for i in(100,200,300,360,420,480,540,580,620,650)))
print('--- p99/force keys in others')
for n in H:
    if n=='B0rough':continue
    q=H[n]; kk=[k for k in sel if 'force' in k.lower()] 
    for k in kk:
        v=col(q,k)
        if np.isfinite(v).any(): print('%-18s %-34s'%(n,k[:34]),' '.join('%8.3g'%np.nanmean(v[i:i+20]) if len(v)>i and np.isfinite(v[i:i+20]).any() else '     nan' for i in(5,20,100,200,300,420,540,650)))
