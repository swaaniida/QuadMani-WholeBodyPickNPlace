"""Best floor posture per goal for V and the V2 candidates, with and without the speed lost when V_400 is tilted by hand (flat, ee-accuracy session). The tilt response shows what holds the policy now, not the optimum of a retrained gait."""
import numpy as np
z=np.load(__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/grid.npz'); H,P,D=z['H'],np.array(z['P']),z['D']; ST=.3244069024; p=np.abs(np.radians(P))
flat=np.interp(P,[-8.1,-3,-2.4,.1,4.8,9.5,13.9,18.3],[.076,.052,0,-.021,-.164,-.420,-.719,-1.026])
i0=list(P).index(0)
for nm,al,sp,sh in (('V',2,0,0),('arm-limit -4',4,0,0),('V + crouch 1',2,3,.04)):
  for lab,w,s in (('stand',1.,0*flat),('walk static',1.5,0*flat),('walk +flat loss',1.5,flat-flat[i0])):
    for m in (.2,1.):
      E=z['floor_E'].copy(); E[...,2]+=.02; r=.8*np.exp(-2*np.abs(E).sum(-1)); S=z['floor_S']; g=z['floor_g']; ht=.4494169+g[:,0]*np.sin(g[:,1]); f=np.clip((.3-ht)/.15,0,1)
      err=(H-ST)[:,None,None]; err=np.where(err<0,np.minimum(err+sh*f,0),err)
      t=m*r+w*np.exp(-.05*np.maximum(D[...,None]-sp*f,0))-5*np.abs(err)-p[None,:,None]-al*S+s[None,:,None]
      F=t.reshape(-1,t.shape[-1]); a,b=np.unravel_index(F.argmax(0),t.shape[:2]); i=np.arange(len(a)); e=np.linalg.norm(E,axis=-1)
      print('%-13s %-17s m%.1f lean %4.1f h %.3f EE %4.1f mm past limit %3.0f%% gain over (-6,.28) %+.2f'%(nm,lab,m,P[b].mean(),H[a].mean(),1e3*e[a,b,i].mean(),100*(S[a,b,i]>.1).mean(),(F.max(0)-t[4,0]).mean()))
