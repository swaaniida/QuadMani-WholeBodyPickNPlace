"""Floor goals: posture that pays most as the mixing ratio m grows, arm_limit at full size versus ramped with m."""
import numpy as np
z=np.load(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/grid.npz'); H,P,D=z['H'],np.array(z['P']),z['D']; ST=.3244069024; p=np.abs(np.radians(P)); n=1
def run(kind,w,m,al,k,free,sp,sh):
    E=z[kind+'_E'].copy(); E[...,2]+=.02; r=.8*np.exp(-2*np.abs(E).sum(-1)); S=z[kind+'_S']; g=z[kind+'_g']; ht=.4494169+g[:,0]*np.sin(g[:,1]); f=np.clip((.3-ht)/.15,0,1)
    err=(H-ST)[:,None,None]; err=np.where(err<0,np.minimum(err+sh*f,0),err)
    t=m*r+w*np.exp(-.05*np.maximum(D[...,None]-sp*f,0))-5*abs(err)-k*np.maximum(p-free,0)[None,:,None]-al*S
    F=t.reshape(-1,t.shape[-1]); a,b=np.unravel_index(F.argmax(0),t.shape[:2]); i=np.arange(len(a)); c=lambda d:(t[n,list(P).index(d)]-t[n,list(P).index(0)]).mean()
    return P[b].mean(),np.quantile(P[b],.95),H[a].mean(),100*(S[a,b,i]>.1).mean(),(F.max(0)-t[n,list(P).index(0)]).mean(),c(10),c(14),c(24),al*S[n,list(P).index(0)].mean(),al*S.max()
for tag,a in (('V',(1,0,0,0)),('G+AL2',(2,.26,5,.08))):
  for w in (1.,1.5):
    for ramp in (0,1):
      for m in (0,.05,.1,.25,.5,.65,.75,1.):
        x=run('floor',w,m,2*(m if ramp else 1),*a); print('%-6s w%.1f %-5s m %.2f | best lean %4.1f p95 %4.1f h %.3f past limit %3.0f%% gain %+.3f | fixed lean 10:%+.3f 14:%+.3f 24:%+.3f | cost upright %.2f'%(tag,w,'ramp' if ramp else 'full',m,*x[:9]))
