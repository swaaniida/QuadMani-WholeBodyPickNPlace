import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=60); P='quadruped_capstone/'
L=[('PiPER70','as2piper-low/l8onmp0b'),('PiPER200','as2piper-low/gdr8lou4')]+[(r.name,'as2rebot-low/'+r.id) for r in api.runs(P+'as2rebot-low') if r.name in('cmp_B0_seed1','cmp_C_seed1','cmp_V_seed1','cmp_V2_seed1','cmp_WG_seed1')]
C=[200,600,1000,1200,1400,1600,1780,2000,2500,3000,4000,4900]
def f(a):
    r=api.run(P+a[1]); h=list(r.scan_history(page_size=2000)); return a[0],h
for n,h in ThreadPoolExecutor(7).map(f,L):
    d={x['_step']:x for x in h}; ks={k for x in h[:5]+h[-5:] for k in x}
    print('==',n,'steps',min(d),max(d)); 
    for lab,c in (('arm std',['noise_std','arm']),('leg std',['noise_std','leg']),('surrogate',['surrogate']),('value loss',['value_function']),('mix',['mixing'])):
        for k in sorted(x for x in ks if all(w in x.lower() for w in c))[:2]:
            v=[]
            for i in C:
                q=[d[j][k] for j in range(i-20,i+21) if j in d and isinstance(d[j].get(k),(int,float))]; v.append(np.mean(q) if q else np.nan)
            print('  %-34s'%k[-34:],*['%8.4f'%x for x in v])
print(C)
