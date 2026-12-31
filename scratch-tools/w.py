import wandb,json,numpy as np
r=wandb.Api(timeout=60).run('quadruped_capstone/as2rebot-low/w9omqy6z')
h=[dict(x) for x in r.scan_history(page_size=1000)]
json.dump(h,open('w_hist.json','w'),default=str)
print(len(h),'rows, last',h[-1].get('iteration'))
keys=sorted({k for x in h for k in x if not k.startswith('_')})
def col(k): return np.array([x.get(k) if isinstance(x.get(k),(int,float)) else np.nan for x in h],float)
print('%-52s %10s %10s %10s %9s'%('key','60-160','300-400','last100','slope t'))
for k in keys:
    v=col(k); a=v[60:]; ok=np.isfinite(a)
    if ok.sum()<100: continue
    n=len(a)//20*20; b=np.nanmean(a[:n].reshape(-1,20),1); t=np.arange(len(b)); b_ok=np.isfinite(b)
    t,b=t[b_ok],b[b_ok]
    if len(b)<5: continue
    p,cov=np.polyfit(t,b,1,cov=True); tt=p[0]/np.sqrt(cov[0,0]) if cov[0,0]>0 else 0
    print('%-52s %10.4g %10.4g %10.4g %9.1f'%(k[:52],np.nanmean(v[60:160]),np.nanmean(v[300:400]),np.nanmean(v[-100:]),tt))
