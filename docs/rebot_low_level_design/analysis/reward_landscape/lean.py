import numpy as np, os
z=np.load(os.path.dirname(os.path.abspath(__file__))+'/grid.npz'); H,P,D=z['H'],np.array(z['P']),z['D']; ST=.3244069024; p=np.abs(np.radians(P))
def rep(tag,kind,w,sp=0,sh=0,free=0.,k=0.,al=0.,sag=.02):
    E=z[kind+'_E'].copy(); E[...,2]+=sag; r=.8*np.exp(-2*np.abs(E).sum(-1)); e=np.linalg.norm(E,axis=-1); S=z[kind+'_S']; g=z[kind+'_g']; ht=.4494169+g[:,0]*np.sin(g[:,1]); f=np.clip((.3-ht)/.15,0,1)
    err=(H-ST)[:,None,None]; err=np.where(err<0,np.minimum(err+sh*f,0),err)
    t=r+w*np.exp(-.05*np.maximum(D[...,None]-sp*f,0))-5*np.abs(err)-k*np.maximum(p-free,0)[None,:,None]-al*S
    F=t.reshape(-1,t.shape[-1]); a,b=np.unravel_index(F.argmax(0),t.shape[:2]); i=np.arange(len(a)); near=t>=F.max(0)-.02
    wp=np.mean([np.ptp(P[near[...,j].any(0)]) for j in i]); wh=np.mean([np.ptp(H[near[...,j].any(1)]) for j in i])
    n=1; c=lambda d: (t[n,list(P).index(d)]-t[n,list(P).index(0)]).mean()
    print('%-22s %-5s posture %.1f | lean %4.1f p95 %4.1f h %.3f | short %.3f rad, >0.1 %4.1f%% EE %4.1f mm | flat %4.1f deg %.3f m | vs upright: 10deg %+.3f 24deg %+.3f'%(tag,kind,w,P[b].mean(),np.quantile(P[b],.95),H[a].mean(),S[a,b,i].mean(),100*(S[a,b,i]>.1).mean(),1e3*e[a,b,i].mean(),wp,wh,c(10),c(24)))
for kind in('floor','air'):
  for w in (1.,1.5):
    for tag,a in (('B0',{}),('C',dict(sp=3,sh=.04)),('G',dict(sp=5,sh=.08,free=.26,k=2)),('G+AL2',dict(sp=5,sh=.08,free=.26,k=2,al=2)),('AL2',dict(al=2)),('AL2 lean.5',dict(al=2,k=.5)),('AL2 lean1',dict(al=2,k=1)),('AL2 lean2',dict(al=2,k=2)),('AL4 lean2',dict(al=4,k=2)),('lean1 only',dict(k=1))): rep(tag,kind,w,**a)
S=z['floor_S']; n=1; need=np.array([next((P[b] for b in range(3,len(P)) if S[n,b,j]<=1e-3),99) for j in range(S.shape[2])]); print('lean needed at h .324 for zero shortfall: mean',need[need<99].mean(),'share >15 deg',(need>15).mean(),'share 0',(need==0).mean())
b0,b1=list(P).index(0),list(P).index(10); d=(S[n,b0]-S[n,b1])/.1745; m=(S[n,b1]>1e-3)&(S[n,b0]<.499); print('shortfall removed per rad of lean where still short:',d[m].mean().round(2),'n',m.sum(),'; leg deviation rad per rad of lean',(D[1,b1]/.1745).round(1))
