import wandb,datetime as D,numpy as np
api=wandb.Api(timeout=40); K=D.timezone(D.timedelta(hours=9))
runs={r.name:r for r in api.runs('quadruped_capstone/as2rebot-low',per_page=50) if r.name in('final_seed1','final2_seed1')}
for n,r in runs.items():
    ks=[k for k in r.summary.keys() if any(s in k.lower() for s in('time','fps'))]; print(n,ks)
    col=[k for k in ks if not k.startswith('_')]
    rows=list(r.scan_history(keys=['_step','_timestamp']+col,min_step=int(0 if n=='final2_seed1' else 7500),page_size=5000))
    T=np.array([[x['_step'],x['_timestamp']]+[x[c] for c in col] for x in rows],float); t0=D.datetime(2027,1,1,20,0,tzinfo=K).timestamp()
    for h in range(0,8):
        m=(T[:,1]>=t0+h*3600)&(T[:,1]<t0+(h+1)*3600); q=T[m]
        if len(q)>20: print(D.datetime.fromtimestamp(t0+h*3600,K).strftime('%H:%M'),'it %d-%d'%(q[0,0],q[-1,0]),'s/it %.2f'%((q[-1,1]-q[0,1])/(q[-1,0]-q[0,0])),' '.join('%s %.3f'%(c.split('/')[-1],q[:,2+i].mean()) for i,c in enumerate(col)))
