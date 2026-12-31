"""Tip error on floor goals: best posture chosen per goal versus one posture for all goals."""
import numpy as np, os
z=np.load(os.path.dirname(os.path.abspath(__file__))+'/grid.npz'); H,P,D=z['H'],np.array(z['P']),z['D']; ST=.3244069024; p=np.abs(np.radians(P)); E=z['floor_E'].copy(); E[...,2]+=.02; S=z['floor_S']; e=1e3*np.linalg.norm(E,axis=-1); r=.8*np.exp(-2*np.abs(E).sum(-1)); i=np.arange(e.shape[2])
g=z['floor_g']; ht=.4494169+g[:,0]*np.sin(g[:,1]); f=np.clip((.3-ht)/.15,0,1)
def show(tag,x,s): print('%-34s mean %5.1f median %5.1f p90 %5.1f max %5.1f | >25mm %3.0f%% >30mm %3.0f%% >50mm %3.0f%% | past joint limit %3.0f%%'%(tag,x.mean(),np.median(x),np.quantile(x,.9),x.max(),100*(x>25).mean(),100*(x>30).mean(),100*(x>50).mean(),100*(s>.1).mean()))
for w,t in ((1.,'stand'),(1.5,'walk')):
  for tag,sp,sh,fr,k,al in (('B0',0,0,0,0,0),('C',3,.04,0,0,0),('G',5,.08,.26,2,0),('G+AL2',5,.08,.26,2,2),('lean1 only',0,0,0,1,0),('V',0,0,0,1,2)):
    err=(H-ST)[:,None,None]; err=np.where(err<0,np.minimum(err+sh*f,0),err)
    T=r+w*np.exp(-.05*np.maximum(D[...,None]-sp*f,0))-5*abs(err)-k*np.maximum(p-fr,0)[None,:,None]-al*S; a,b=np.unravel_index(T.reshape(-1,T.shape[-1]).argmax(0),T.shape[:2]); show(tag+' '+t+' per goal',e[a,b,i],S[a,b,i])
for d in (0,6,8,10,14): b=list(P).index(d); show('one posture h .324 lean %d'%d,e[1,b],S[1,b])
