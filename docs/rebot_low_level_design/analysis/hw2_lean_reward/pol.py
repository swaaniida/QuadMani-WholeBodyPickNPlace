"""Two policies on the same hardware at their own pose: term differences. usage: pol.py CAT A B"""
import sys,numpy as np
from fit import run
cat,A,B=sys.argv[1:4]; r=[run(x,cat) for x in (A,B)]; n=r[0]['n']; Z=[]
from fit import cond,groups
def own(arg):
    d,n,a,w,off=cond(arg,cat); a=np.concatenate([a,(a[...,n.index('leg_total')]+d['mix']*a[...,n.index('arm_total')])[...,None]],-1); k=off==0; a,w,o=a[k],w[k],off[k]; g=np.random.default_rng(0); W=np.array([.2,.8]) if 0 else None
    return n+['J'],groups(a,w,o)[1][0],np.array([groups(a,w,o,g)[1][0] for _ in range(300)])
n,a,sa=own(A); _,b,sb=own(B); s=np.sqrt(sa.var(0)+sb.var(0)); i=n.index
print(cat,A,'-',B,'pitch %.1f / %.1f'%(a[i('pitch')],b[i('pitch')]),'J %.3f / %.3f'%(a[i('J')],b[i('J')])); print('  '+' | '.join('%s %+.3f (%.3f)'%(n[j],a[j]-b[j],s[j]) for j in sorted(range(len(n)),key=lambda j:-abs(a[j]-b[j])) if n[j].startswith(('leg/','arm/','J')) and abs(a[j]-b[j])>.003))
