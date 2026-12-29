import sys,numpy as np
import hw
from hw import *
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ik6(p,Rt,seeds,n=70):
    for s in seeds:
        q=np.clip(s,LO,HI)
        for _ in range(n):
            fk(q); X=d.xmat[TCP].reshape(3,3); ep=p-d.xpos[TCP]
            er=.5*sum(np.cross(X[:,i],Rt[:,i]) for i in range(3))
            if np.linalg.norm(ep)<3e-3 and np.linalg.norm(er)<.035 and np.trace(X.T@Rt)>2.9: 
                return q
            Jp=np.zeros((3,m.nv));Jr=np.zeros((3,m.nv)); mujoco.mj_jacBody(m,d,Jp,Jr,TCP)
            J=np.vstack([Jp[:,DA],.3*Jr[:,DA]]); e=np.r_[ep,.3*er]
            q=np.clip(q+np.clip(J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e),-.3,.3),LO,HI)
    return None
BODY=[(.3244,0.),(.32,np.radians(8)),(.30,np.radians(10)),(.28,np.radians(12)),(.26,np.radians(10)),(.24,np.radians(12)),(.22,np.radians(15)),(.30,np.radians(-8))]
# is upright gripper "roll 0" the end_link frame with z up? tool frame: x=approach
def goal(a):
    x,y,z,dn,dr,dp,dy,tag=a
    yaw=np.arctan2(y,x-.098); Rt=Rz(yaw+dy)@Ry(dn+dp)@Rx(dr); w=np.array([x,y,z])
    for i,(h,bp) in enumerate(BODY):
        B=Ry(bp); q=ik6(B.T@(w-[0,0,h]),B.T@Rt,[np.r_[yaw,s[1:]] for s in SEEDS[:3]])
        if q is not None:
            mar=np.min(np.minimum(q-LO,HI-q)[1:5]); g=B.T@np.array([0,0,-9.81]); fk(q); t=np.abs(grav(.5,g)); return tag,i,mar,t,x,z,np.hypot(np.hypot(x-.098,y),z-Z0)
    return tag,-1,0,np.zeros(6),x,z,np.hypot(np.hypot(x-.098,y),z-Z0)
def sph(n,r,p,yw,law,do,tag,z0=Z0):
    o=[]
    while len(o)<n:
        R_,P_,Y_=rng.uniform(*r),rng.uniform(*np.radians(p)),rng.uniform(-yw,yw)
        x=.098+R_*np.cos(P_)*np.cos(Y_);y=R_*np.cos(P_)*np.sin(Y_);z=z0+R_*np.sin(P_)
        if z<.02 or (x<.36 and abs(y)<.13 and z<.56): continue
        dd=rng.uniform(-1,1,3)*do; o.append((x,y,z,law(P_),*dd,tag))
    return o
def low(n,tag,do):
    o=[]
    while len(o)<n:
        rh=rng.uniform(.30,.60);Y_=rng.uniform(-.8,.8);z=rng.uniform(.02,.25)
        x=.098+rh*np.cos(Y_);y=rh*np.sin(Y_)
        if x<.34 and abs(y)<.2: continue
        dd=rng.uniform(-1,1,3)*do; o.append((x,y,z,np.radians(rng.uniform(50,90)),*dd,tag))
    return o
new=lambda P:np.clip(np.radians(30)-P,0,np.pi/2); old=lambda P:np.radians(50.7)-P
if __name__=='__main__':
    n=260
    G=(sph(n,(.35,.80),(-72,60),1.2,old,np.full(3,.08),'70N sampler as is (arm-base centre)',.4494)
      +sph(n,(.35,.65),(-72,60),1.2,old,np.full(3,.08),'r065 sampler as is (arm-base centre)',.4494)
      +sph(n,(.30,.62),(-45,50),1.0,new,np.radians([30,15,15]),'NEW mid-air')
      +low(n,'NEW low band',np.radians([30,10,15])))
    with Pool(64) as P: o=P.map(goal,G,chunksize=2)
    for t in dict.fromkeys(g[-1] for g in G):
        s=[x for x in o if x[0]==t]; ok=[x for x in s if x[1]>=0]
        T=np.array([x[3] for x in ok])
        print('%-40s feasible %.1f%%  of ok: level-stand %.1f%%  margin>0.05 %.1f%%  J2/J3/J4 p95 %s frac J2>9Nm %.2f, z<.15: ok %s'%(t,100*len(ok)/len(s),100*np.mean([x[1]==0 for x in ok]),100*np.mean([x[2]>.05 for x in ok]),np.percentile(T,95,axis=0)[1:4].round(1),np.mean(T[:,1]>9),'%d/%d'%(sum(x[1]>=0 for x in s if x[5]<.15),sum(x[5]<.15 for x in s))))
        for lo_ in np.arange(.3,.8,.1):
            k=[x for x in s if lo_<=x[6]<lo_+.1]
            if k: print('    r %.1f-%.1f  n=%d ok %.0f%%'%(lo_,lo_+.1,len(k),100*np.mean([x[1]>=0 for x in k])),end='')
        print()
    print('\nleg IK, feet fixed at nominal stance')
    fk([0,-.8,-1.4,.3,0,0]); F=np.array([d.xpos[bid(m,l+'_foot')] for l in LEG]); hipx=.2119;L1,L2_=.212,.21344
    for h,bp in((.3244,0),(.32,10),(.30,10),(.30,15),(.28,15),(.27,20),(.24,15),(.24,0),(.21,10)):
        B=Ry(np.radians(bp)); r=[]
        for i in(0,2):
            w=np.r_[F[i,0],F[i,1],.028]; b=B.T@(w-[0,0,h]); hx=hipx if i==0 else -hipx
            dx,dz=b[0]-hx,b[2]; D=np.hypot(dx,dz); c=(D*D-L1**2-L2_**2)/(2*L1*L2_)
            if abs(c)>1: r.append('unreach'); continue
            kn=-np.arccos(c); r.append('%s calf %.2f'%('F' if i==0 else 'R',kn)+('' if -2.7677<kn<-.8133 else ' LIMIT'))
        print(' h=%.3f pitch=%d'%(h,bp),r)
    print('\nhome pose candidates (tool-down 30deg)')
    for x,z in((.40,.50),(.42,.55),(.45,.60),(.38,.60)):
        q=ik6(np.array([x,0,z-.3244]),Ry(np.radians(30)),SEEDS)
        if q is None: print(x,z,None); continue
        fk(q); c=com(); print(' tcp x%.2f z%.2f q='%(x,z),q.round(3),'com x %.4f z %.3f front load %.3f'%(c[0],c[2],(c[0]+.211)/.424),'tau g',grav(0).round(2), 'r,elev',round(np.hypot(x-.098,z-Z0),3),round(np.degrees(np.arctan2(z-Z0,x-.098)),1))
