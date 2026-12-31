import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low/'
J=[('HW2','u7u5qmcs',2400),('HW2','u7u5qmcs',2850),('HW2c','3k7r2m78',1900),('HW2c','3k7r2m78',2400),('HW2c','rlmgh3ze',2850),('V4','V',2850),('delay','v874xo18',2650)]
def g(a):
    n,i,c=a; r=api.run(P+i) if i!='V' else list(api.runs(P[:-1],filters={'display_name':'cmp_V4_seed1'}))[0]; return list(r.scan_history(min_step=c-50,max_step=c+51))
with ThreadPoolExecutor(7) as e: H=list(e.map(g,J))
print('%-40s'%'',*['%9s'%(j[0]+str(j[2])) for j in J]); print('%-40s'%'n',*['%9d'%len(h) for h in H])
for k in sorted(set(x for h in H for r in h[:1] for x in r if any(s in x for s in ('Reset','Guard','Terrain','terrain','episode','Fall','fall')))):
    v=[[r[k] for r in h if isinstance(r.get(k),(int,float))] for h in H]; print('%-40s'%k[-40:],*['%9.4f'%np.mean(x) if x else '      nan' for x in v])
