"""Fixed-base arm hold test: old IK-from-measured-angle target vs IK accumulated on the previous command.
Rigid-body MuJoCo dynamics (arm block only), 400 Hz implicit PD, 50 Hz command. Gains/armature are ASSUMED. Read only."""
import sys,numpy as np
import val
from val import *
from hw import mujoco
m.opt.disableflags|=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
KP=np.array([100,100,100,30,30,20.]); KD=np.array([5,5,5,1.5,1.5,1.]); EFF=np.array([27,27,27,7,7,7.])
RATE=np.array([3,3,3,6,6,6.]); ARM=.02; DT=.0025; N=1600
IMAX=np.array([.15,.15,.15,.2,.2,.2])
FORMS=sys.argv[1].split(",") if len(sys.argv)>1 else ("A0","An","Aa","B.2","B.05","C.02")
PAY=[float(x) for x in sys.argv[2].split(",")] if len(sys.argv)>2 else (0,.5,1.)
if len(sys.argv)>3: N=int(float(sys.argv[3])/DT)
def dyn(q,v,mp,g):
    fk(q); d.qvel[:]=0; d.qvel[DA]=v; m.opt.gravity[:]=g; mujoco.mj_forward(m,d)
    M=np.zeros((m.nv,m.nv)); mujoco.mj_fullM(m,M,d.qM); J=np.zeros((3,m.nv));Jr=np.zeros((3,m.nv)); mujoco.mj_jacBody(m,d,J,Jr,TCP); J=J[:,DA]
    return M[np.ix_(DA,DA)]+ARM*np.eye(6)+mp*J.T@J, d.qfrc_bias[DA]-J.T@(mp*g), np.vstack([J,Jr[:,DA]])
def run(a):
    G,form,kf,mp,delay=a; x,y,z,dn,dr,dp,dy,tag=G
    yaw=np.arctan2(y,x-.098); Rw=Rz(yaw+dy)@Ry(dn+dp)@Rx(dr)
    for h,bp in BODY:
        B=Ry(bp); p=B.T@(np.array([x,y,z])-[0,0,h]); Rt=B.T@Rw
        qs=ik6(p,Rt,[np.r_[yaw,s[1:]] for s in SEEDS[:3]])
        if qs is not None: break
    else: return None
    g=B.T@np.array([0,0,-9.81]); q=np.clip(qs+.1*np.array([1,1,-1,1,-1,1]),LO,HI); v=np.zeros(6)
    kp=KP*kf; cmd=q.copy(); buf=[cmd.copy()]*(delay+1); hist=[]; I=np.zeros(6)
    for k in range(N):
        if k%8==0:
            fk(q); X=d.xmat[TCP].reshape(3,3); e=np.r_[p-d.xpos[TCP],.5*sum(np.cross(X[:,i],Rt[:,i]) for i in range(3))]
            tg=grav(0,g); J=np.zeros((3,m.nv));Jr=np.zeros((3,m.nv)); mujoco.mj_jacBody(m,d,J,Jr,TCP); J=np.vstack([J[:,DA],Jr[:,DA]])
            dq=J.T@np.linalg.solve(J@J.T+.05**2*np.eye(6),e)
            if form=='A0': new=q+dq                      # current code
            elif form=='An': new=q+dq+tg/KP              # + gravity, nominal Kp
            elif form=='Aa': new=q+dq+tg/kp              # + gravity, actual Kp (= MIT t_ff)
            elif form[0]=='B': new=np.clip(cmd+float(form[1:])*dq,q-EFF/KP,q+EFF/KP)  # accumulate on previous command
            else:                                        # C: Aa + slow clamped integral of the IK error
                I=np.clip(I+float(form[1:])*dq,-IMAX,IMAX); new=q+dq+tg/kp+I
            cmd=cmd+np.clip(new-cmd,-RATE*.02,RATE*.02); buf=buf[1:]+[cmd+(tg/kp if form[0]=='B' else 0)]
            hist.append(1e3*np.linalg.norm(e[:3]))
        M,b,_=dyn(q,v,mp,g); u=np.clip(kp*(buf[0]-q)-KD*v,-EFF,EFF); sat=np.abs(kp*(buf[0]-q)-KD*v)>EFF
        D=np.where(sat,0,KD*DT+kp*DT*DT); v=v+np.linalg.solve(M+np.diag(D),DT*(u-b)-np.where(sat,0,kp*DT*DT)*v); q=q+DT*v
        if not np.isfinite(q).all() or abs(q).max()>20: return tag,form,kf,mp,delay,999.,999.
    t=np.array(hist[-25:]); return tag,form,kf,mp,delay,t.mean(),np.ptp(t)
if __name__=='__main__':
    n=16; Gs=sph(n,(.30,.62),(-45,50),1.0,new,np.radians([30,15,15]),'mid')+low(n,'low',np.radians([30,10,15]))
    jobs=[(G,f,k,p_,1) for G in Gs for f in FORMS for k in(.8,1.,1.2) for p_ in PAY]
    with Pool(48) as P: o=[r for r in P.imap_unordered(run,jobs,chunksize=4) if r]
    print('TCP error mm: mean / worst; last column = goals still moving >1 mm in the final 0.5 s (20 ms delay)')
    for t in('mid','low'):
        for f in FORMS:
            for p_ in PAY:
                print(t,f,p_,'kg',' | '.join('Kp x%.1f %6.1f /%6.1f osc %d/%d'%(k,np.mean([r[5] for r in s]),max(r[5] for r in s),sum(r[6]>1 for r in s),len(s)) for k in(.8,1.,1.2) for s in [[r for r in o if r[:4]==(t,f,k,p_)]]))
