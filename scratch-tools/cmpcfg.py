import wandb,json
api=wandb.Api(timeout=40); g=lambda n: list(api.runs('quadruped_capstone/as2rebot-low',filters={'display_name':n}))[0]
a,b=g('final_seed1'),g('cmp_HW2c_seed1')
def flat(d,p=''):
    o={}
    for k,v in d.items():
        if isinstance(v,dict): o.update(flat(v,p+k+'/'))
        else: o[p+k]=v
    return o
A,B=flat(a.config),flat(b.config); print(a.id,a.state,a.created_at,'items',len(A),len(B))
for k in sorted(set(A)|set(B)):
    if A.get(k)!=B.get(k): print('DIFF',k,str(A.get(k))[:70],'|',str(B.get(k))[:70])
H=list(a.scan_history(keys=['_step','RewardTotal/leg_before_div100'])); c={h['_step']:h for h in list(g('cmp_HW2_seed1').scan_history(keys=['_step','RewardTotal/leg_before_div100'],max_step=60))}
print('last',H[-1]['_step']); print([(h['_step'],round(h['RewardTotal/leg_before_div100'],2),round(c[h['_step']]['RewardTotal/leg_before_div100'],2)) for h in H if h['_step'] in (0,1,5,10,20,30,40,50)])
