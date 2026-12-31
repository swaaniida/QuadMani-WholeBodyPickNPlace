# best pitch per goal (parabola through the top three offsets) with bootstrap over robots
import sys,numpy as np; from nfit import get,mean
rng=np.random.default_rng(0)
def top(n,O,M):
    X=np.array([mean(M[o])[[n.index('pitch'),n.index('J')]] for o in O]); i=min(max(X[:,1].argmax(),1),len(O)-2); c=np.polyfit(X[i-1:i+2,0],X[i-1:i+2,1],2); p=-c[1]/2/c[0]; z=list(O).index(0.); return X[z,0],p,np.polyval(c,p)-X[z,1],X[:,1].argmax() in(0,len(O)-1)
for name in sys.argv[1:]:
    for g,l in enumerate(('25 cm high, 35 cm','25 cm high, 55 cm','5 cm high, 35 cm','5 cm high, 55 cm')):
        n,O,M=get(name,g)
        if len(M[0.][0])<3 or O.min()==0: continue
        r=top(n,O,M); B=np.array([top(n,O,{o:[x[rng.integers(0,len(x),len(x))] for x in M[o]] for o in O})[:3] for _ in range(300)]); print('%-9s %-20s own %5.1f best %5.1f (%.1f) lost %.3f (%.3f) %s'%(name,l,r[0],r[1],B[:,1].std(),r[2],B[:,2].std(),'EDGE' if r[3] else ''))
