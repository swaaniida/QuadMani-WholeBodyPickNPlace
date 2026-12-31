import wandb,numpy as np
from concurrent.futures import ThreadPoolExecutor
api=wandb.Api(timeout=40); P='quadruped_capstone/as2rebot-low/'
def g(x):
    r=api.run(P+x); return r,[h for h in r.scan_history(min_step=0,max_step=20000)]
with ThreadPoolExecutor(2) as e: a,b=e.map(g,('u7u5qmcs','u7u5qmcs'))
r,h=a; print(r.name,r.state,'last',r.lastHistoryStep,'|',b[0].name,b[0].state,b[0].lastHistoryStep)
ks=[k for k in h[-1] if any(s in k for s in ('Guard/','support_ratio','episode_length','failures_per_1000','EE/position_mean','pitch'))]
it=np.array([x['_step'] for x in h])
for k in ks:
    v=lambda c:np.mean([x[k] for x,i in zip(h,it) if abs(i-c)<=5 and x.get(k) is not None] or [np.nan])
    try: print(k,[round(float(v(c)),4) for c in (1000,1200,1400,1600,1800)])
    except TypeError: pass
