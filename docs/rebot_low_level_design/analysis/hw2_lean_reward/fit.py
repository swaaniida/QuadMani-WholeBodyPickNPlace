"""Slope of every reward term against real body pitch at the policy's own posture. usage: fit.py NAME[,NAME2] ... ; each argument is one condition (seeds joined)"""
import numpy as np,sys
from tab import load
CATS=dict(low=[2,3],high=[0,1],all=[0,1,2,3]); B=400; WIN=4.5
def cond(arg,cat='low',win=WIN):
    d=load(arg.split(',')); n=d['names']; c=CATS[cat]; a=d['acc'][:,c]; w=d['cnt'][:,c]; return d,n,a,w,d['off']
def groups(a,w,off,idx=None):
    O=np.unique(off); out=[]
    for o in O:
        k=np.where((off==o)&(w.sum(1)>0))[0]; k=k if idx is None else k[idx.integers(0,len(k),len(k))]; out.append(((a[k].sum(0)/w[k].sum(0)[:,None])*(w.sum(0)/w.sum())[:,None]).sum(0))      # same share of standing and walking for every offset
    return O,np.array(out)
def fit(O,M,ip,win):
    x=M[:,ip]-M[O==0,ip]; k=np.abs(x)<=win; W=np.where(O[k]==0,2.,1.)**.5      # offset 0 has twice the robots
    X=np.stack([np.ones(k.sum()),x[k],x[k]**2],1); return np.linalg.lstsq(X*W[:,None],M[k]*W[:,None],rcond=None)[0],k.sum()
def run(arg,cat='low',win=WIN):
    d,n,a,w,off=cond(arg,cat,win); nr=d['nr']; ip=n.index('pitch')
    J=(a[...,n.index('leg_total')]+d['mix']*a[...,n.index('arm_total')])[...,None]; np_=J-a[...,[n.index('leg/pitch_excess')]]; a=np.concatenate([a,J,np_],-1); n=n+['J','J_nopitch']
    O,M=groups(a,w,off); c,nk=fit(O,M,ip,win); rng=np.random.default_rng(0); bs=np.array([fit(*(lambda q:(q[0],q[1]))(groups(a,w,off,rng)),ip,win)[0] for _ in range(B)]); return dict(O=O,M=M,n=n,c=c,se=bs.std(0),bs=bs,nk=nk,nr=nr,w=w)
if __name__=='__main__':
    cat='low'
    if sys.argv[1] in CATS: cat=sys.argv.pop(1)
    for arg in sys.argv[1:]:
        r=run(arg,cat); n=r['n']; g=lambda k:n.index(k); print('\n==',arg,cat,'points in fit',r['nk']); show=['pitch','err','height','goal_z','ee','j2lim','vx','cmd_vx','fail','leg/pitch_excess','J_nopitch','J']
        print('  off '+' '.join('%9s'%s[-9:] for s in show))
        for o,m in zip(r['O'],r['M']): print('%5.1f '%o+' '.join('%9.4f'%m[g(s)] for s in show))
        c,se=r['c'],r['se']; best=-r['bs'][:,1,g('J')]/(2*r['bs'][:,2,g('J')]); q=c[2,g('J')]
        print('J slope %+.4f (%.4f) per deg, curvature %.5f, best shift %+.1f deg [%.1f, %.1f]'%(c[1,g('J')],se[1,g('J')],2*q,-c[1,g('J')]/(2*q),*np.quantile(best,[.025,.975]))); T=[(c[1,i]*(1 if not k.startswith('arm/') else 1),se[1,i],2*c[2,i],k) for i,k in enumerate(n) if k.startswith(('leg/','arm/')) or k in('J_nopitch','fail','vx','height','ee')]
        print('  '+' | '.join('%s %+.4f (%.4f) q%+.4f'%(k,s,e,q2) for s,e,q2,k in sorted(T,key=lambda t:-t[0]) if abs(s)>.0008 or k in('fail','ee')))
