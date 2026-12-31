import numpy as np, os
z=np.load(os.path.dirname(os.path.abspath(__file__))+'/grid.npz'); H,P,D=z['H'],z['P'],z['D']; ST=.3244069024; p=np.radians(P)
def ee(E,sag): e=E.copy(); e[...,2]+=sag; return .8*np.exp(-2*np.abs(e).sum(-1)), np.linalg.norm(e,axis=-1)
def total(kind,sag,walk,sp,sh,pe,al,k):
    r,e=ee(z[kind+'_E'],sag); S=z[kind+'_S']; gh=z[kind+'_g']; ht=.4494169+gh[:,0]*np.sin(gh[:,1]); w=np.clip((.3-ht)/.15,0,1)
    dev=np.maximum(D[...,None]-sp*w,0); post=(1.5 if walk else 1.)*np.exp(-.05*dev)
    err=(H-ST)[:,None,None]; err=np.where(err<0,np.minimum(err+sh*w,0),err); base=-5*np.abs(err)
    return r+post+base-pe*np.maximum(np.abs(p)[None,:,None]-.26,0)-al*S, e, S
n0=list(H).index(ST) if ST in H else int(np.abs(H-ST).argmin()); p0=list(P).index(0)
P=np.array(P)
for kind in ('floor','air'):
    print('==',kind,'share with arm request past margin at nominal pose %.2f; J at limit'%(z[kind+'_S'][n0,p0]>0).mean(), 'short mean %.3f'%z[kind+'_S'][n0,p0].mean())
    for sag in (.02,0.):
      for walk in (0,1):
        print('sag',sag,'walk',walk)
        for name,a in dict(B0=(0,0,0,0),C=(3,.04,0,0),G=(5,.08,2,0),G_AL2=(5,.08,2,2),V_AL05=(0,0,0,.5),V_AL1=(0,0,0,1),V_AL2=(0,0,0,2),V_AL4=(0,0,0,4)).items():
            t,e,Sx=total(kind,sag,walk,*a,0) if False else total(kind,sag,walk,*a,1)
            f=t.reshape(-1,t.shape[-1]); i=f.argmax(0); a_,b_=np.unravel_index(i,t.shape[:2]); g=np.arange(len(i)); top=f.max(0)
            near=t>=top-.02; hp=np.array([P[near[...,k].any(0)].max()-P[near[...,k].any(0)].min() for k in g]); hh=np.array([np.ptp(H[near[...,k].any(1)]) for k in g])
            print('%7s opt pitch %5.1f (p95 %4.1f) h %.3f | EE %5.1f mm >5cm %4.1f%% short>0.1rad %4.1f%% | gain over upright %+.3f | flat zone(0.02): pitch %4.1f deg, h %.3f m, cells %4.1f'%(name,P[b_].mean(),np.quantile(P[b_],.95),H[a_].mean(),1e3*e[a_,b_,g].mean(),100*(e[a_,b_,g]>.05).mean(),100*(Sx[a_,b_,g]>.1).mean(),(top-t[n0,p0]).mean(),hp.mean(),hh.mean(),near.sum((0,1)).mean()))
