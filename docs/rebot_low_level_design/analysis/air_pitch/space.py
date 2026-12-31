"""Which hand positions the arm reaches (training IK and gripper direction, 1 cm, joint margin) against body pitch; feet on flat ground."""
import sys,math,numpy as np,torch
sys.path.insert(0,sys.argv[1]); import grid as G
torch.set_num_threads(2); rng=np.random.default_rng(0); n=2500
# uniform in volume, 0..60 deg sideways, up to 1.0 m from the training centre, 0.30..1.45 m high
P=[]
while len(P)<n:
    v=rng.uniform([0,-1.0,-.15],[1.0,1.0,1.0]); r=np.linalg.norm(v); a=abs(math.atan2(v[1],v[0]))
    if .30<r<1.0 and a<1.05: P.append([r,math.asin(v[2]/r),math.atan2(v[1],v[0])])
P=np.array(P); sph=torch.tensor(P); z=G.CZ+P[:,0]*np.sin(P[:,1]); x=P[:,0]*np.cos(P[:,1]); inside=P[:,0]<=.70
vol=(1.0*2.0*1.15); out=[]
for h in (.324,.36):
    for p in (-20,-15,-10,-5,0,5,10):
        ew,sh,q=G.settle(sph,torch.full((n,),h),torch.full((n,),math.radians(p)),40,90); e=ew.norm(dim=1).numpy(); q=q.numpy(); mar=np.minimum(q-G.LO.numpy(),G.HI.numpy()-q).min(1); ok=e<.01; ok2=ok&(mar>.1)
        f=lambda m:'%5.1f%%'%(100*ok[m].mean()); hi=np.quantile(z[ok],.995)
        print('h %.3f pitch %4d | training range z<.5 %s .5-.8 %s >.8 %s | margin .1 rad, >.8 %5.1f%% | beyond .70 m: z<.5 %s .5-.8 %s .8-1.1 %s >1.1 %s | highest %.2f m'%(h,p,f(inside&(z<.5)),f(inside&(z>=.5)&(z<.8)),f(inside&(z>=.8)),100*ok2[inside&(z>=.8)].mean(),f(~inside&(z<.5)),f(~inside&(z>=.5)&(z<.8)),f(~inside&(z>=.8)&(z<1.1)),f(~inside&(z>=1.1)),hi),flush=True)
