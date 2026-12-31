import wandb,numpy as np,pickle
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
D=pickle.load(open('/tmp/spd.pkl','rb')); act=[(d[3][0,1],d[3][-1,1],d[0]) for d in D]
K=['_step','_timestamp','Perf/collection time','Perf/learning_time','Perf/total_fps']
def g(n):
    r=list(api.runs(P,filters={'display_name':n}))[0]
    h=np.array([[x[k] for k in K] for x in r.scan_history(keys=K,page_size=5000)]); k=np.array([sum(a<=t<=b for a,b,_ in act) for t in h[:,1]]); wall=np.diff(h[:,1],prepend=np.nan)
    o=['== '+n]
    for c in sorted(set(k)):
        m=(k==c)&(wall<60)
        if m.sum()>30: o.append('  %d run(s) n=%d collect %.2f learn %.2f sum %.2f wall %.2f'%(c,m.sum(),*[np.median(h[m,j]) for j in (2,3)],np.median(h[m,2]+h[m,3]),np.nanmean(wall[m])))
    try:
        e=r.history(stream='system',samples=2000)
        for c in e.columns:
            if any(s in c for s in ('gpu.0.gpu','gpu.0.memoryAllocated','gpu.0.powerWatts','gpu.0.sm','cpu','proc.memory.rssMB')) and e[c].dtype!=object:
                t=e['_timestamp'].values; kk=np.array([sum(a<=x<=b for a,b,_ in act) for x in t]); 
                o.append('  %-34s '%c+' | '.join('%d: med %.4g p90 %.4g'%(q,e[c][kk==q].median(),e[c][kk==q].quantile(.9)) for q in sorted(set(kk)) if (kk==q).sum()>5))
    except Exception as ex: o.append('  system: %r'%ex)
    return '\n'.join(o)
with ThreadPoolExecutor(5) as e: print('\n'.join(e.map(g,['cmp_HW2_seed1','cmp_HW2c_seed1','cmp_W_seed1','cmp_V4d6k_seed1'])))
