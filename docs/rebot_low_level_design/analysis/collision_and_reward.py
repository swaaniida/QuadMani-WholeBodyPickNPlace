import sys,numpy as np
from collections import Counter
P='/data/team/users/suhwan/vbc-as2piper/'
sys.dont_write_bytecode=True
sys.path[:0]=['/tmp/as2-drawing-deps',P+'mujoco_mount_compare/.deps',P+'mujoco_mount_compare',P+'docs/as2_back_profiles']
import mujoco, verify_thor_low_reach as V
from multiprocessing import Pool
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
r=V.robot('rebot'); m,d=r.m,r.d; Z0=.5896
r.stance(.3244); FEET=d.xpos[r.feet].copy()
def body(h,bp):
    d.qpos[:3]=[0,0,h]; d.qpos[3:7]=[np.cos(bp/2),0,np.sin(bp/2),0]; B=Ry(bp); dev=0
    for l,f in zip(V.LEGS,FEET):
        b=B.T@(f-[0,0,h]); hx=.2119 if l[0]=='F' else -.2119
        x,z=b[0]-hx,b[2]; D=np.hypot(x,z); c=np.clip((D*D-.212**2-.21344**2)/(2*.212*.21344),-1,1); k=-np.arccos(c)
        t=np.arctan2(-x,-z)-np.arctan2(.21344*np.sin(k),.212+.21344*np.cos(k))
        d.joint(l+'_hip_joint').qpos[0]=0; d.joint(l+'_thigh_joint').qpos[0]=t; d.joint(l+'_calf_joint').qpos[0]=k
        dev+=abs(t-.8)+abs(k+1.6)
    mujoco.mj_kinematics(m,d); return dev
LO,HI=r.lim.T; jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
S=[np.array(s) for s in([0,-1.2,-1.2,0,0,0],[0,-2.2,-1.3,-.5,0,0],[0,-2.8,-1.6,.5,0,0])]
def ik(p,Rt,q,wr=.3,n=70):
    q=np.clip(q,LO,HI)
    for _ in range(n):
        r.put(q); mujoco.mj_comPos(m,d); X=d.xmat[r.tcp].reshape(3,3); ep=p-d.xpos[r.tcp]; er=.5*sum(np.cross(X[:,i],Rt[:,i]) for i in range(3))
        if np.linalg.norm(ep)<3e-3 and (wr==0 or np.trace(X.T@Rt)>2.998): return q,0.
        mujoco.mj_jacBody(m,d,jp,jr,r.tcp); J=np.vstack([jp[:,r.dof],wr*jr[:,r.dof]]); e=np.r_[ep,wr*er]
        q=np.clip(q+np.clip(J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e),-.3,.3),LO,HI)
    r.put(q); return None,p-d.xpos[r.tcp]
BODY=[(.3244,0),(.32,8),(.30,10),(.28,12),(.26,10),(.24,12),(.22,15)]
def goal(a):
    x,y,z,dn,dr,dp,dy,tag=a; yaw=np.arctan2(y,x-.098); Rt=Rz(yaw+dy)@Ry(dn+dp)@Rx(dr); why=Counter()
    for i,(h,bp) in enumerate(BODY):
        body(h,np.radians(bp))
        for s in S:
            q,_=ik(np.array([x,y,z]),Rt,np.r_[yaw,s[1:]])
            if q is None: why['noIK']+=1; continue
            hit=r.hits(q)
            if r.finger_low()<0: hit.add('finger<floor')
            if not hit: return tag,i,None,z
            why.update(hit)
    return tag,-1,(why.most_common(1) or [('?',0)])[0][0],z
rng=np.random.default_rng(1)
def sph(n,z0,rr,p,yw,law,do,tag,box):
    o=[]
    while len(o)<n:
        R_,P_,Y_=rng.uniform(*rr),rng.uniform(*np.radians(p)),rng.uniform(-yw,yw)
        x=.098+R_*np.cos(P_)*np.cos(Y_);y=R_*np.cos(P_)*np.sin(Y_);z=z0+R_*np.sin(P_)
        if z<.02 or(box and x<.36 and abs(y)<.15 and z<.56): continue
        o.append((x,y,z,law(P_),*(rng.uniform(-1,1,3)*np.radians(do)),tag))
    return o
def low(n,tag):
    o=[]
    while len(o)<n:
        rh=rng.uniform(.30,.60);Y_=rng.uniform(-.8,.8);z=rng.uniform(.02,.25);x=.098+rh*np.cos(Y_);y=rh*np.sin(Y_)
        if x<.36 and abs(y)<.2: continue
        dn=np.radians(rng.uniform(50,90)); dr,dp,dy=rng.uniform(-1,1,3)*np.radians([30,0,30]) 
        # lowest open-finger corner below TCP plane must stay >= 1 cm: half width .0793, half thickness .0199
        need=.0793*abs(np.sin(dr))*np.cos(dn)+.0199*np.cos(dn)*np.cos(dr)+.01
        if z<need: continue
        o.append((x,y,z,dn,dr,dp,dy,tag))
    return o
if __name__=='__main__':
    for nm,q in(('home A x.42 z.55',[0,-1.056,-.247,-.286,0,0]),('home B x.45 z.60',[0,-1.079,-.488,-.067,0,0]),('home C',[0,-.9,-.8,.32,0,0]),('zero',[0]*6)):
        body(.3244,0); h=r.hits(np.array(q)); t,a=r.tool(); print(nm,'hits',h,'tcp',t.round(3),'tool down deg',round(np.degrees(np.arcsin(-a[2])),1))
    n=220; new=lambda P:np.clip(np.radians(30)-P,0,np.pi/2)
    G=(sph(n,.4494,(.35,.65),(-72,60),1.2,lambda P:np.radians(50.7)-P,[4.6]*3,'r065 sampler ported as is',False)
       +sph(n,Z0,(.30,.62),(-45,50),1.0,new,[30,15,15],'mid-air (new)',True)+low(n,'low band (new)'))
    with Pool(96) as P_: o=P_.map(goal,G,chunksize=1)
    for t in dict.fromkeys(g[-1] for g in G):
        s=[x for x in o if x[0]==t]; ok=[x for x in s if x[1]>=0]
        print('%-28s collision-free %.1f%% (n=%d)  solved level-stance %.1f%%  fail reasons %s'%(t,100*len(ok)/len(s),len(s),100*sum(x[1]==0 for x in ok)/len(s),dict(Counter(x[2] for x in s if x[1]<0))))
    print('\nstatic reward trade, zero command; EE position error from position-only IK')
    f=lambda z:np.clip((z-.15)/.2,0,1)
    for g in((.45,0,.03),(.55,0,.03),(.50,0,.20)):
        print(' goal',g)
        for h,bp in((.3244,0),(.32,5),(.32,10),(.30,10),(.27,0),(.24,0),(.28,15)):
            dev=body(h,np.radians(bp)); e=None
            for s in S:
                q,er=ik(np.array(g),np.eye(3),s,0.); 
                v=np.zeros(3) if q is not None else er
                if e is None or np.linalg.norm(v)<np.linalg.norm(e): e=v
            L1=np.abs(e).sum(); L2=np.linalg.norm(e); ss=np.exp(-.05*dev); w=f(g[2])
            cur=(.8*np.exp(-2*L1),-5*abs(h-.3244),ss)
            hl=.22+w*.08; prop=(.8*np.exp(-2*L1)+.4*np.exp(-(L2/.04)**2),-5*max(0,hl-h,h-.335),(.3+.7*w)*ss)
            print('  h%.3f p%2d err %5.1fmm legdev %.2f | current ee %.3f h %.3f still %.3f = %.3f | proposed %.3f %.3f %.3f = %.3f'%(h,bp,L2*1e3,dev,*cur,sum(cur),*prop,sum(prop)))
