import wandb,numpy as np,pickle
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low'
D=pickle.load(open('/tmp/spd.pkl','rb')); act=[(d[3][0,1],d[3][-1,1]) for d in D]
def g(n):
    r=list(api.runs(P,filters={'display_name':n}))[0]; e=r.history(stream='system',samples=1500,pandas=False); o=['== %s %d'%(n,len(e))]
    if not e: return o[0]
    ks=sorted({k for x in e for k in x}); t0=e[0]
    for c in ks:
        if not any(s in c for s in ('gpu.0.gpu','gpu.0.memory','gpu.0.powerWatts','gpu.0.powerPercent','gpu.0.temp','system.cpu','proc.')): continue
        b={}
        for x in e:
            v=x.get(c); t=x.get('_timestamp')
            if isinstance(v,(int,float)) and t: b.setdefault(sum(a<=t<=z for a,z in act),[]).append(v)
        if b: o.append('  %-38s'%c+' | '.join('%d run: %.4g (p10 %.4g p90 %.4g)'%(k,np.median(v),np.percentile(v,10),np.percentile(v,90)) for k,v in sorted(b.items()) if len(v)>5))
    return '\n'.join(o)
with ThreadPoolExecutor(3) as e: print('\n'.join(e.map(g,['cmp_HW2_seed1','cmp_HW2c_seed1','cmp_W_seed1'])))
r=list(api.runs(P,filters={'display_name':'cmp_HW2c_seed1'}))[0]; print(r.metadata.get('gpu'),r.metadata.get('cpu_count'),r.metadata.get('cpu_count_logical'),r.metadata.get('gpu_nvidia'))
