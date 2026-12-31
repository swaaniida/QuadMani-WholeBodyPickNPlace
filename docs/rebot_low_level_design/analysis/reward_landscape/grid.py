"""Reward landscape over body height/pitch for reBot goals. Same goal frame, IK update, limits and reward formulas as the training code; statics only."""
import math, sys, numpy as np, torch, xml.etree.ElementTree as ET
torch.set_num_threads(1); torch.set_default_dtype(torch.float64); torch.manual_seed(0)
import os
r=ET.parse(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../../low-level-as2rebot/resources/robots/as2rebot/urdf/as2rebot_training.urdf')).getroot()
J={j.get('name'):j for j in r.findall('joint')}
def rpy(a):
    x,y,z=a; cx,sx,cy,sy,cz,sz=math.cos(x),math.sin(x),math.cos(y),math.sin(y),math.cos(z),math.sin(z)
    return torch.tensor([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],[sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])
F=lambda s:[float(v) for v in s.split()]
CH=[J['rebot_joint%d'%i] for i in range(1,7)]+[J['rebot_end_joint']]
T=[(rpy(F(j.find('origin').get('rpy'))),torch.tensor(F(j.find('origin').get('xyz'))),F(j.find('axis').get('xyz'))[2] if j.get('type')!='fixed' else None) for j in CH]
LO=torch.tensor([float(CH[i].find('limit').get('lower')) for i in range(6)]); HI=torch.tensor([float(CH[i].find('limit').get('upper')) for i in range(6)])
HOME=torch.tensor([0.,-1.402,-.666,-.642,0.,0.]); STAND=.3244069024; AB=torch.tensor([.098,0.,.12501]); CZ=STAND+.12501
def fk(q):                      # arm base frame: tip position, rotation, Jacobian at the tip
    n=len(q); R=torch.eye(3).expand(n,3,3); p=torch.zeros(n,3); ax=[];o=[]
    for i,(Rj,t,s) in enumerate(T):
        p=p+(R@t); R=R@Rj
        if s is not None:
            a=q[:,i]*s; c,si=a.cos(),a.sin(); z=torch.zeros(n); 
            ax.append(R[:,:,2]*s); o.append(p)
            R=R@torch.stack([torch.stack([c,-si,z],1),torch.stack([si,c,z],1),torch.stack([z,z,z+1],1)],1)
    Jv=torch.stack([torch.cross(a,p-b,dim=1) for a,b in zip(ax,o)],2); return p,R,torch.cat([Jv,torch.stack(ax,2)],1)
def half_err(Rd,R):             # isaacgym orientation_error = axis*sin(angle/2)
    E=Rd@R.transpose(1,2); v=torch.stack([E[:,2,1]-E[:,1,2],E[:,0,2]-E[:,2,0],E[:,1,0]-E[:,0,1]],1)/2
    s=v.norm(dim=1).clamp(min=1e-12); c=((E.diagonal(dim1=1,dim2=2).sum(1)-1)/2).clamp(-1,1); th=torch.atan2(s,c); return v/s[:,None]*torch.sin(th/2)[:,None]
def ry(t): 
    c,s=t.cos(),t.sin(); z=torch.zeros_like(c); return torch.stack([torch.stack([c,z,s],1),torch.stack([z,z+1,z],1),torch.stack([-s,z,c],1)],1)
def goalR(pitch,yaw):
    c,s=yaw.cos(),yaw.sin(); z=torch.zeros_like(c); Rz=torch.stack([torch.stack([c,-s,z],1),torch.stack([s,c,z],1),torch.stack([z,z,z+1],1)],1); return Rz@ry(pitch)
def settle(sph,h,th,steps=60,hold=140):  # goal moves from the start pose on the sphere, arm follows with the VBC IK and clamping
    n=len(sph); start=torch.tensor([.5168,.5062,0.]).expand(n,3); q=HOME.expand(n,6).clone(); Rb=ry(th); u=None
    for k in range(steps+hold):
        s=torch.lerp(start,sph,min(1.,(k+1)/steps)); l,p,y=s.T
        w=torch.stack([l*p.cos()*y.cos(),l*p.cos()*y.sin(),l*p.sin()],1)+torch.tensor([.098,0,CZ]); w[:,2]-=h      # relative to base_link
        pb=torch.einsum('nji,nj->ni',Rb,w)-AB; Rg=Rb.transpose(1,2)@goalR(-p+.6,y)
        tip,R,Jc=fk(q); dx=torch.cat([pb-tip,half_err(Rg,R)],1)
        u=torch.einsum('nji,nj->ni',Jc,torch.linalg.solve(Jc@Jc.transpose(1,2)+.0025*torch.eye(6),dx)); 
        if k==steps+hold-1: break
        q=torch.maximum(torch.minimum(q+u,HI),LO)
    req=q+u; short=((LO+.1-req).clamp(min=0)+(req-HI+.1).clamp(min=0)).max(1)[0].clamp(max=.5)
    ew=torch.einsum('nij,nj->ni',Rb,pb-tip); return ew,short,q      # goal minus tip, world axes
L1,L2=.212,.21344
def leg_dev(h,th,free=False):   # min over fore/aft body shift of sum|dq| of 12 joints; hips stay 0; feet planted (or free to step)
    best=1e9
    def sols(dx,dz):            # thigh,calf with foot at (dx,-dz) in the pitched base frame
        d2=dx*dx+dz*dz; c=(d2-L1*L1-L2*L2)/(2*L1*L2)
        if abs(c)>1: return None
        k=-math.acos(c); 
        if not -2.7677<=k<=-.8133: return None
        a=math.atan2(-dx,dz)-math.atan2(L2*math.sin(k),L1+L2*math.cos(k)); return a,k
    f0x=-(L1*math.sin(.8)+L2*math.sin(-.8)); f0z=L1*math.cos(.8)+L2*math.cos(.8); c,s=math.cos(th),math.sin(th)
    if free:
        tot=0
        for hx in (.2119,-.2119):
            hz=h-hx*s; b=1e9        # hip height above ground after pitching forward
            for k in np.arange(-2.7677,-.8133,.004):
                A=L1+L2*math.cos(k); B=L2*math.sin(k); m=math.hypot(A,B); v=(hz-(STAND-f0z))/m
                if abs(v)>1: continue
                for sg in (1,-1): a=sg*math.acos(v)-math.atan2(B,A)-th; b=min(b,abs(a-.8)+abs(k+1.6))
            tot+=2*b
        return tot
    for shift in np.arange(-.12,.121,.002):
        tot=0
        for hx in (.2119,-.2119):
            X=hx+f0x-shift; Z=-(h-(STAND-f0z)) ; bx=c*X-s*Z; bz=s*X+c*Z   # world foot rel. base, rotated into base
            q=sols(bx-hx,-bz)
            if q is None: tot=1e9;break
            tot+=2*(abs(q[0]-.8)+abs(q[1]+1.6))
        best=min(best,tot)
    return best
def goals(n,floor):
    out=[]; g=torch.Generator().manual_seed(1)
    while len(out)<n:
        u=torch.rand(3,generator=g).tolist(); y=-1.2+2.4*u[2]
        if floor: z=.02+.13*u[0]; d=CZ-z; rm=max(d/math.sin(math.pi/2.5)+1e-4,.35); l=rm+(.7-rm)*u[1]; p=-math.asin(d/l)
        else: l=.35+.35*u[0]; p=-math.pi/2.5+(math.pi/3+math.pi/2.5)*u[1]
        x=[l*math.cos(p)*math.cos(y),l*math.cos(p)*math.sin(y),l*math.sin(p)]
        if (-.30<x[0]<.25 and abs(x[1])<.112 and -.2<x[2]<.05) or (-.4<x[0]<.25 and abs(x[1])<.25 and x[2]<-.2) or x[2]+CZ<.02: continue
        if not floor and x[2]+CZ<.30: continue
        out.append([l,p,y])
    return torch.tensor(out)
if __name__=='__main__':
    H=[.3444,.3244069024,.31,.295,.28,.265,.25,.235,.22]; P=list(range(-6,25,2)); N=200; res={}
    # tests: FK Jacobian against finite differences, leg zero, home consistency
    q=HOME+.3*torch.rand(3,6); p0,R0,Jc=fk(q); e=1e-6
    for i in range(6):
        d=torch.zeros(6); d[i]=e; assert (((fk(q+d)[0]-p0)/e-Jc[:,:3,i]).abs().max()<1e-5)
    assert leg_dev(STAND,0.)<1e-6, leg_dev(STAND,0.)
    D=np.array([[leg_dev(h,math.radians(p)) for p in P] for h in H]); Df=np.array([[leg_dev(h,math.radians(p),True) for p in P] for h in H])
    print('leg dev, planted\n',np.round(D,1)); print('free feet\n',np.round(Df,1))
    for name,fl in (('floor',1),('air',0)):
        g=goals(N,fl); E=np.zeros((len(H),len(P),N,3)); Sh=np.zeros((len(H),len(P),N)); 
        for a,h in enumerate(H):
            for b,p in enumerate(P):
                ew,sh,q=settle(g,torch.full((N,),h),torch.full((N,),math.radians(p))); E[a,b]=ew.numpy(); Sh[a,b]=sh.numpy()
        res[name+'_E']=E; res[name+'_S']=Sh; res[name+'_g']=g.numpy(); print(name,'done',flush=True)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),'grid.npz'),H=H,P=P,D=D,Df=Df,**res)
