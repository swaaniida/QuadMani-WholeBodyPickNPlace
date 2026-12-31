import wandb
rs={r.name:r for r in wandb.Api(timeout=40).runs('quadruped_capstone/as2rebot-low',filters={'display_name':{'$in':['diag_V4_delay6k','cmp_V4d6k_seed1']}})}
def flat(d,p=''):
    o={}
    for k,v in d.items(): o.update(flat(v,p+k+'/') if isinstance(v,dict) else {p+k:v})
    return o
a,b=[flat(dict(rs[n].config)) for n in ('diag_V4_delay6k','cmp_V4d6k_seed1')]
for k in sorted(set(a)|set(b)):
    if a.get(k)!=b.get(k) and 'hash' not in k and 'sha' not in k: print('  ',k[:70],str(a.get(k))[:50],'->',str(b.get(k))[:50])
