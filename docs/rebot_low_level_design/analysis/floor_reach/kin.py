"""Joint 2 angle that the arm needs (no limits) for a goal, from body lean, roll and height. URDF model; numpy only."""
import numpy as np, xml.etree.ElementTree as T
U='/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/e87b0d41-9ab8-43f3-9ca7-b934bd9045a0/scratchpad/ree/code/resources/robots/as2rebot/urdf/as2rebot_training_camera.urdf'
J={j.get('name'):j for j in T.parse(U).getroot().findall('joint')}
def rpy(r,p,y):
    c,s=np.cos,np.sin; return np.array([[c(y)*c(p),c(y)*s(p)*s(r)-s(y)*c(r),c(y)*s(p)*c(r)+s(y)*s(r)],[s(y)*c(p),s(y)*s(p)*s(r)+c(y)*c(r),s(y)*s(p)*c(r)-c(y)*s(r)],[-s(p),c(p)*s(r),c(p)*c(r)]])
def org(n): o=J[n].find('origin'); return np.array([float(v) for v in o.get('xyz').split()]),rpy(*[float(v) for v in o.get('rpy').split()])
M=org('low_adapter_to_rebot_fixed'); O=[org('rebot_joint%d'%i) for i in range(1,7)]+[org('rebot_end_joint')]; A=[np.array([float(v) for v in J['rebot_joint%d'%i].find('axis').get('xyz').split()]) for i in range(1,7)]
def rot(a,t): K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
def fk(q):
    p,R=M; p=p.copy(); ax=[];oo=[]
    for i in range(6): p=p+R@O[i][0]; R=R@O[i][1]; ax.append(R@A[i]); oo.append(p); R=R@rot(A[i],q[i])
    p=p+R@O[6][0]; R=R@O[6][1]; return p,R,np.array([np.r_[np.cross(a,p-o),a] for a,o in zip(ax,oo)]).T
def quat(o): x,y,z,w=o; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def log(R): t=np.arccos(np.clip((np.trace(R)-1)/2,-1,1)); v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]); return v/2 if t<1e-7 else v*t/(2*np.sin(t))
def ik(goal,o,pitch,height,roll=0.,q0=(0.,-3.,-1.9,-.07,0.,0.)):
    """goal: x, y ahead of the body centre and z above ground [m]; o: goal orientation (body yaw frame); degrees in, margin of joint 2 [deg] out"""
    B=rpy(np.radians(roll),np.radians(pitch),0.); g=B.T@(np.array(goal)-[0,0,height]); R=B.T@(o if np.ndim(o)==2 else quat(o)); q=np.array(q0,float)
    for _ in range(200):
        p,r,Jc=fk(q); e=np.r_[g-p,r@log(r.T@R)]
        if np.abs(e).max()<1e-9: break
        d=np.linalg.solve(Jc.T@Jc+1e-8*np.eye(6),Jc.T@e); q=q+d*min(1.,.3/np.abs(d).max())
    return np.degrees(q[1]+3.14),q,np.abs(e).max()
