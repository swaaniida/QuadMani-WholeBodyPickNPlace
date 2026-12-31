"""near.py results: table by offset, then term changes between the own pose and another offset. usage: nfit.py NAME GOAL [OFFSET] [speed]"""
import numpy as np,sys
def get(name,goal,speeds=(0,1,2)):
    d=np.load('out/%s.npz'%name); n=list(d['names']); a=d['acc']/d['cnt'][:,None]; J=a[:,n.index('leg_total')]+d['mix']*a[:,n.index('arm_total')]; a=np.column_stack([a,J,J-a[:,n.index('leg/pitch_excess')]]); n+=['J','J_nopitch']; k=d['goal']==goal
    O=np.unique(d['off']); M={o:[a[k&(d['off']==o)&(d['speed']==v)] for v in speeds] for o in O}; return n,O,M
mean=lambda c:np.mean([x.mean(0) for x in c],0); se=lambda c:np.sqrt(np.sum([x.var(0,ddof=1)/len(x) for x in c],0))/len(c)
if __name__=='__main__':
    name,goal=sys.argv[1],int(sys.argv[2]); sp=(int(sys.argv[4]),) if len(sys.argv)>4 else (0,1,2); n,O,M=get(name,goal,sp); show=['pitch','height','J','J_nopitch','leg/pitch_excess','leg/base_height','leg/walking_dof','leg/stand_still','leg/arm_limit','leg/collision','ee','vx','q2','q3','fail']
    print(name,'goal',goal,'speeds',sp,'\n   off '+' '.join('%9s'%s[-9:] for s in show))
    for o in O: m,s=mean(M[o]),se(M[o]); print('%6.1f '%o+' '.join('%9.3f'%m[n.index(x)] for x in show),' seJ %.3f'%s[n.index('J')])
    if len(sys.argv)>3 and sys.argv[3]!='-':
        o=float(sys.argv[3]); D=mean(M[o])-mean(M[0.]); s=np.sqrt(se(M[o])**2+se(M[0.])**2); T=sorted([(D[i],s[i],x) for i,x in enumerate(n) if x.startswith(('leg/','arm/','J'))],key=lambda t:t[0]); print('  change to pitch %.1f: '%mean(M[o])[n.index('pitch')]+' | '.join('%s %+.3f (%.3f)'%(x,a,b) for a,b,x in T if abs(a)>.002))
