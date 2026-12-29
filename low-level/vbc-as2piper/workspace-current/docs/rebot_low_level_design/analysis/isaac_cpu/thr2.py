"""Which threshold separates hard from soft landings? No assumed cap. T is also given relative to trot load per foot."""
import numpy as np,os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),'foot_forces'); T=np.array([18,40,70,85,100,115,130,150,175,200,225,250]); W=229.9
print('T [N]                ',*['%6d'%t for t in T]); print('T / trot load(115N)  ',*['%6.2f'%(t/(W/2)) for t in T]); print('same on reBot [N]    ',*['%6.0f'%(t*259.9/W) for t in T])
allr=[]
for f in('200N45k','70N45k','200N9k8','70N9k8'):
    p=D+'/%s_plane.npz'%f
    F=np.load(p)['F'][:,8:]; st=[]
    for e in range(F.shape[1]):
        for l in range(4):
            x=F[:,e,l]; on=np.r_[0,(x>2).astype(int),0]; a=np.flatnonzero(np.diff(on)==1); b=np.flatnonzero(np.diff(on)==-1)
            st+=[x[i:j] for i,j in zip(a,b) if 5<=j-i<=25]
    st=st[::max(1,len(st)//4000)]
    pk=np.array([s.max()/s.mean() for s in st]); imp=np.array([s.sum() for s in st])
    P=np.array([[np.clip(s-t,0,None).sum() for t in T] for s in st])
    # A: flatten every stance by 20% keeping its impulse
    Q=np.array([[np.clip(s.mean()+.8*(s-s.mean())-t,0,None).sum() for t in T] for s in st]); gain=(P-Q).mean(0)
    # B: rank correlation of the penalty with peakiness, impulse regressed out by ranks
    rk=lambda v:np.argsort(np.argsort(v)).astype(float)
    def pc(a,b,c):
        a,b,c=map(rk,(a,b,c)); r=np.corrcoef([a,b,c]); return (r[0,1]-r[0,2]*r[1,2])/np.sqrt((1-r[0,2]**2)*(1-r[1,2]**2)+1e-12)
    cor=[pc(P[:,k],pk,imp) if P[:,k].std()>0 else 0 for k in range(len(T))]
    allr.append(gain/gain.max()); print(f,'strides',len(st),'\n  softening gain/max ',*['%6.2f'%v for v in gain/gain.max()],'\n  corr with peakiness',*['%6.2f'%v for v in cor])
print('mean softening gain  ',*['%6.2f'%v for v in np.mean(allr,0)])
