import numpy as np,sys,os
D=os.path.dirname(os.path.abspath(__file__))+'/'
for f in sys.argv[1:]:
    z=np.load(D+f+'.npz'); x=z['x']; nd=len(z['dof']); t=np.arange(len(x))*.02; ez=100*(x[...,10+nd+2]-z['origin'][:,2])-2.; gx=x[...,7+nd:9+nd]-x[...,10+nd:12+nd]
    for c,n in ((0,'stand'),(4,'walk')):
        e=ez[:,c:c+4]; o=[];
        for k in range(4):
            v=e[:,k]; a=int(np.argmax((v<.3)&(t>4))); b=a+int(np.argmin(v[a:])); tol=.5 if c==0 else .8; out=np.nonzero((np.abs(v)>tol)&(t>4))[0]; o.append((v[b],v[b:b+100].max(),t[out[-1]]-3.5))
        o=np.array(o); print('%-16s %-5s lowest %+5.2f cm, rebound %+5.2f cm, settled %.1f s after the start of the descent, rms last second %.2f cm, fell %d'%(f,n,o[:,0].mean(),o[:,1].mean(),o[:,2].mean(),np.sqrt((e[t>12]**2).mean()),z['fell'][c:c+4].sum()))
