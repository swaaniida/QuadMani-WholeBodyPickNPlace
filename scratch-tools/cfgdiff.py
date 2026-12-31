import wandb
R={r.name:r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low',filters={'display_name':{'$in':['cmp_V4_seed1','cmp_V4_seed2']}})}
def flat(d,p=''):
    o={}
    for k,v in d.items(): o.update(flat(v,p+k+'.')) if isinstance(v,dict) else o.__setitem__(p+k,v)
    return o
a,b=(flat(dict(R['cmp_V4_seed%d'%i].config)) for i in (1,2)); print('seed2',R['cmp_V4_seed2'].id,R['cmp_V4_seed2'].state,R['cmp_V4_seed2'].lastHistoryStep)
for k in sorted(set(a)|set(b)):
    if a.get(k,'-')!=b.get(k,'-'): print('  ',k,str(a.get(k,'-'))[:60],'->',str(b.get(k,'-'))[:60])
print('init',a.get('init_checkpoint'),b.get('init_checkpoint'))
