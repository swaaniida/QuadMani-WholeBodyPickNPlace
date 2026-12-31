"""One-sided differences and standing only"""
import sys,numpy as np
from fit import cond,groups
def tab(arg,cats):
    from tab import load
    d=load(arg.split(',')); n=d['names']+['J','Jn','Jpose']; ip=n.index('pitch'); rng=np.random.default_rng(0)
    a=d['acc'][:,cats]; w=d['cnt'][:,cats]; f=lambda k:a[...,n.index(k)]; J=f('leg_total')+d['mix']*f('arm_total'); pose=f('leg/pitch_excess')+f('leg/arm_limit')+f('leg/base_height')+d['mix']*f('arm_total'); nocol=J-f('leg/collision')
    a=np.concatenate([a,J[...,None],nocol[...,None],pose[...,None]],-1); off=d['off']; R=[]
    for b in range(301):
        O,M=groups(a,w,off,rng if b else None); z=np.where(O==0)[0][0]; x=M[:,ip]-M[z,ip]; r=[]
        for side in (-1,1):
            k=[i for i in range(len(O)) if 0<abs(x[i])<=4.5 and np.sign(x[i])==side]; k=np.array(k+[z]); r.append([np.polyfit(x[k],M[k,j],1)[0] for j in range(len(n)-3,len(n))])
        R.append(r)
    R=np.array(R); print(arg,cats,'own pitch %.1f'%M[z,ip]); 
    for s,l in ((0,'toward back'),(1,'toward front')): print('   %s: '%l+' | '.join('%s %+.3f (%.3f)'%(q,R[0,s,j],R[1:,s,j].std()) for j,q in enumerate(('all','all but collision','pose terms'))))
for arg in sys.argv[1:]:
    tab(arg,[2,3]); tab(arg,[2])
