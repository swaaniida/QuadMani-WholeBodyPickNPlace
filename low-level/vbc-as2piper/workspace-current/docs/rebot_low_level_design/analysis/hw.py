"""reBot HW numbers for the low-level design: mass, foot load, leg gains, arm reach/gravity torque. Read only."""
import sys,json,numpy as np
from multiprocessing import Pool
R='/data/team/users/suhwan/vbc-as2piper/'
sys.path.insert(0,R+'mujoco_mount_compare/.deps')
import mujoco
U=R+'low-level/resources/robots/as2rebot/urdf/as2rebot_b601dm_thor_low_frame.urdf'
OLD=R+'low-level-as2piper-head-orin-deploy/resources/robots/as2piper/urdf/as2piper_head_orin_training.urdf'
LEG=['FL','FR','RL','RR']; FOOT_R=.028
def load(u):
    import re,os
    t=open(u).read(); base=os.path.dirname(u)
    t=re.sub(r'filename="([^"]+)"',lambda k:'filename="%s"'%os.path.normpath(os.path.join(base,k.group(1).replace('package://',''))),t)
    if '<compiler' not in t: t=re.sub(r'(<robot[^>]*>)',r'\1<mujoco><compiler strippath="false" fusestatic="false" discardvisual="false" inertiafromgeom="false" balanceinertia="true"/></mujoco>',t,1)
    p='m_%d_%s'%(os.getpid(),os.path.basename(u)); open(p,'w').write(t)
    m=mujoco.MjModel.from_xml_path(p); os.remove(p); return m,mujoco.MjData(m)
def bid(m,n): return mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
def jid(m,n): return mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)
def qa(m,n): return m.jnt_qposadr[jid(m,n)]
def da(m,n): return m.jnt_dofadr[jid(m,n)]
m,d=load(U)
AJ=['rebot_joint%d'%i for i in range(1,7)]; QA=[qa(m,j) for j in AJ]; DA=[da(m,j) for j in AJ]
LO,HI=np.array([m.jnt_range[jid(m,j)] for j in AJ]).T
TCP=bid(m,'rebot_end_link'); AB=bid(m,'rebot_base_link'); L2=bid(m,'rebot_link2')
free=[j for j in range(m.njnt) if m.jnt_type[j]==0]
def setlegs(d,m,pf=''):
    for l in LEG:
        for n,v in(('hip',0),('thigh',.8),('calf',-1.6)): d.qpos[qa(m,l+'_'+n+'_joint')]=v
def fk(q,extra=None):
    d.qpos[:]=0
    if free: d.qpos[m.jnt_qposadr[free[0]]+3]=1
    setlegs(d,m); d.qpos[QA]=q; d.qpos[qa(m,'rebot_finger_left')]=.045; d.qpos[qa(m,'rebot_finger_right')]=-.045
    mujoco.mj_kinematics(m,d); mujoco.mj_comPos(m,d)
def com(): return (m.body_mass[:,None]*d.xipos).sum(0)/m.body_mass.sum()
MOV=[b for b in range(m.nbody) if (mujoco.mj_id2name(m,1,b) or '').startswith('rebot_') and b!=AB]
def grav(payload,g=np.array([0,0,-9.81])):
    t=np.zeros(6)
    for b in MOV:
        J=np.zeros((3,m.nv)); mujoco.mj_jacBodyCom(m,d,J,None,b); t-=J[:,DA].T@(m.body_mass[b]*g)
    J=np.zeros((3,m.nv)); mujoco.mj_jac(m,d,J,None,d.xpos[TCP],TCP); t-=J[:,DA].T@(payload*g)
    return t
def ik(p,ax,seeds):
    """position + tool-axis(x) direction; roll free. base frame."""
    best=None
    for s in seeds:
        q=np.clip(s,LO,HI)
        for _ in range(60):
            fk(q); X=d.xmat[TCP].reshape(3,3)[:,0]
            e=np.r_[p-d.xpos[TCP],.25*np.cross(X,ax)]
            if X@ax<0: e[3:]+=.05*np.array([0,1,0])
            if np.linalg.norm(p-d.xpos[TCP])<2e-3 and X@ax>np.cos(.03): return q
            Jp=np.zeros((3,m.nv));Jr=np.zeros((3,m.nv)); mujoco.mj_jacBody(m,d,Jp,Jr,TCP)
            J=np.vstack([Jp[:,DA],.25*Jr[:,DA]])
            dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),e); q=np.clip(q+np.clip(dq,-.25,.25),LO,HI)
    return None
rng=np.random.default_rng(0)
SEEDS=[np.array(s) for s in ([0,-1.2,-1.2,0,0,0],[0,-2.2,-1.3,-.5,0,0],[0,-2.8,-1.6,.5,0,0],[0,-.6,-1.8,.8,0,0])]
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
H0=None
def cell(a):
    r,p,dn,h,bp=a   # r,elev from shoulder-height yaw centre; tool down-angle world; body height; nose-down body pitch
    C=np.array([.098,0,Z0]); w=C+r*np.array([np.cos(p),0,np.sin(p)])
    if w[2]<.02: return None
    B=Ry(bp); pb=B.T@(w-np.array([0,0,h])); ax=B.T@np.array([np.cos(dn),0,-np.sin(dn)])
    q=ik(pb,ax,SEEDS)
    if q is None: return (a,None)
    fk(q); g=B.T@np.array([0,0,-9.81]); t0=grav(0,g); t5=grav(.5,g); t15=grav(1.5,g)
    c=B@com(); return (a,q,np.abs(t0),np.abs(t5),np.abs(t15),c)
Z0=.3244069+.12501+.08465+.05555
if __name__=='__main__':
    for nm,u in(('old piper+orin',OLD),('reBot low frame',U)):
        mm,dd=load(u); dd.qpos[:]=0
        fr=[j for j in range(mm.njnt) if mm.jnt_type[j]==0]
        if fr: dd.qpos[mm.jnt_qposadr[fr[0]]+3]=1
        setlegs(dd,mm)
        arm=dict(zip(AJ,[0,-.8,-1.4,.3,0,0])) if 'reBot' in nm else {'piper_joint2':1.1,'piper_joint3':-.55}
        for k,v in arm.items(): dd.qpos[qa(mm,k)]=v
        mujoco.mj_forward(mm,dd)
        M=mm.body_mass.sum(); c=(mm.body_mass[:,None]*dd.xipos).sum(0)/M
        F=np.array([dd.xpos[bid(mm,l+'_foot')] for l in LEG]) if bid(mm,'FL_foot')>=0 else None
        if F is None: print('no foot body'); continue
        xf,xr=F[0,0],F[2,0]; front=(c[0]-xr)/(xf-xr); N=np.array([front/2]*2+[(1-front)/2]*2)*M*9.81
        tau=np.zeros((4,3)); I=np.zeros((4,3)); full=np.zeros((mm.nv,mm.nv)); mujoco.mj_fullM(mm,full,dd.qM)
        for i,l in enumerate(LEG):
            J=np.zeros((3,mm.nv)); mujoco.mj_jac(mm,dd,J,None,F[i],bid(mm,l+'_foot'))
            for k,n in enumerate(('hip','thigh','calf')):
                a=da(mm,l+'_'+n+'_joint'); tau[i,k]=dd.qfrc_bias[a]-J[2,a]*N[i]; I[i,k]=full[a,a]
        arma=np.array([.026,.026,.038]); Ie=I.max(0)+arma; ts=np.abs(tau).max(0)
        kp=np.maximum.reduce([np.full(3,80.),ts/.12,Ie*(2*np.pi*5)**2]); kd=2*.7*np.sqrt(kp*Ie)
        print(f'\n{nm}: M={M:.3f} W={M*9.81:.1f}N com={c.round(4)} foot x {xf:.3f}/{xr:.3f} y {F[0,1]:.3f} front load {front:.3f}\n N={N.round(1)} tau_static={ts.round(2)} I+arm={Ie.round(4)} kp={kp.round(2)} kd={kd.round(3)} foot z={F[0,2]:.4f}')
        print(' two-foot trot load/foot %.1fN, three-foot mean %.1fN'%(M*9.81/2,M*9.81/3))
    fk([0]*6); print('shoulder J2 base frame',d.xpos[L2],'tcp@0',d.xpos[TCP],'Z0 world',Z0)
    fd=[bid(m,n) for n in('rebot_finger_left_link','rebot_finger_right_link')]
    ex=[]
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in fd and m.geom_type[g]==7:
            i=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
            ex.append((v-d.xpos[TCP])@d.xmat[TCP].reshape(3,3))
    v=np.vstack(ex); print('finger extents in TCP frame',v.min(0).round(4),v.max(0).round(4))
    # A) mid-air reach vs radius (standing, level): tool along ray + offset
    A=[(r,np.radians(p),np.radians(dn),.3244,0.) for r in np.arange(.25,.76,.05) for p in range(-70,61,10) for dn in(0,30,60,90)]
    # B) floor: tcp height .03, body height x pitch
    B=[]
    for h in(.32,.30,.27,.24,.21):
        for bp in(0,5,10,15,20,25):
            for x in np.arange(.30,.86,.05):
                for dn in(60,75,90):
                    dx=x-.098; dz=.03-Z0; B.append((np.hypot(dx,dz),np.arctan2(dz,dx),np.radians(dn),h,np.radians(bp)))
    with Pool(48) as P: ra=P.map(cell,A,chunksize=4); rb=P.map(cell,B,chunksize=4)
    print('\nA level stance: feasible tool-down angles per (r,elev)')
    print('elev  '+' '.join('%11.2f'%r for r in np.arange(.25,.76,.05)))
    D={tuple(np.round(x[0][:3],3)):x for x in ra if x}
    for p in range(-70,61,10):
        row=[]
        for r in np.arange(.25,.76,.05):
            s=[str(dn) for dn in(0,30,60,90) if (k:=tuple(np.round((r,np.radians(p),np.radians(dn)),3))) in D and D[k][1] is not None]
            row.append(','.join(s) or '-')
        print('%4d  '%p+' '.join('%11s'%s for s in row))
    lim=np.array([27,27,27,7,7,7.])
    for i,n in((2,'0kg'),(3,'0.5kg'),(4,'1.5kg')):
        T=np.array([x[i] for x in ra if x and x[1] is not None]); print('A grav |tau| max',n,T.max(0).round(2),'p95',np.percentile(T,95,axis=0).round(2))
    Rr=[(x[0][0],x[3]) for x in ra if x and x[1] is not None]
    for r in np.arange(.25,.76,.1): 
        T=[t for q,t in Rr if abs(q-r)<.03]
        if T: print('  r=%.2f 0.5kg max tau'%r,np.max(T,0).round(2))
    print('\nB floor tcp z=3cm: forward x range feasible (any tool-down 60/75/90), whole-body COM margin to front feet')
    fx=None
    for h in(.32,.30,.27,.24,.21):
        o=[]
        for bp in(0,5,10,15,20,25):
            s=[x for x in rb if x and x[1] is not None and x[0][3]==h and abs(x[0][4]-np.radians(bp))<1e-9]
            xs=[.098+x[0][0]*np.cos(x[0][1]) for x in s]
            o.append('%2d°:%s'%(bp,'%.2f-%.2f(com %.3f)'%(min(xs),max(xs),max(x[5][0] for x in s)) if s else '-'))
        print(' h=%.2f '%h,'  '.join(o))
