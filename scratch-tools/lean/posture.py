"""Static whole-body postures for EE goals: arm IK of the training code, planted feet, real masses. usage: posture.py out.npz part nparts"""
import sys,math,numpy as np,torch
sys.path.insert(0,sys.argv[4]); import grid as G, mujoco
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
m=mujoco.MjModel.from_xml_path(sys.argv[5]); d=mujoco.MjData(m); jid=lambda n:m.joint(n)
LEG=['%s_%s_joint'%(l,j) for l in ('FL','FR','RL','RR') for j in ('hip','thigh','calf')]; ARM=['rebot_joint%d'%i for i in range(1,7)]
qa=[jid(n).qposadr[0] for n in LEG+ARM]; va=[jid(n).dofadr[0] for n in LEG+ARM]; feet=[m.body(l+'_foot').id for l in ('FL','FR','RL','RR')]; ee=m.body('rebot_end_link').id; M=m.body_mass.sum(); g=9.81
H=[.345,.324,.31,.295,.28,.265,.25]; P=np.arange(-15,27.6,2.5); SH=np.arange(-.06,.0601,.02)
goals=[(x,y,z) for z in (.05,.15,.25,.35,.5,.7,.9) for y in (0.,.8) for x in (.25,.35,.45,.55,.65) if .35<=math.hypot(x,z-G.CZ)<=.70]
sph=torch.tensor([[math.hypot(x,z-G.CZ),math.atan2(z-G.CZ,x),y] for x,y,z in goals])
L1,L2=G.L1,G.L2; f0x=-(L1*math.sin(.8)+L2*math.sin(-.8)); f0z=2*L1*0+L1*math.cos(.8)+L2*math.cos(.8)
def leg(h,th,shift):
    out=[]; c,s=math.cos(th),math.sin(th)
    for hx in (.2119,-.2119):
        X=hx+f0x-shift; Z=-(h-(G.STAND-f0z)); bx=c*X-s*Z; bz=s*X+c*Z; dx,dz=bx-hx,-bz; k=(dx*dx+dz*dz-L1*L1-L2*L2)/(2*L1*L2)
        if abs(k)>1: return None
        k=-math.acos(k)
        if not -2.7677<k<-.8133: return None
        out+=[(math.atan2(-dx,dz)-math.atan2(L2*math.sin(k),L1+L2*math.cos(k)),k)]
    return out
part,n=int(sys.argv[2]),int(sys.argv[3]); R=[]; J=np.zeros((3,m.nv)); JF=np.zeros((4,3,m.nv))
combos=[(h,p) for h in H for p in P][part::n]
for h,p in combos:
    th=math.radians(p); k=len(goals); ew,short,q=G.settle(sph,torch.full((k,),h),torch.full((k,),th)); err=ew.norm(dim=1).numpy(); q=q.numpy()
    mar=np.minimum(q-G.LO.numpy(),G.HI.numpy()-q); sv=torch.linalg.svdvals(G.fk(torch.tensor(q))[2][:,:3]).numpy()[:,-1]
    for sh in SH:
        l=leg(h,th,sh)
        if l is None: continue
        for i in range(k):
            d.qpos[:]=0; d.qpos[:3]=(0,0,h); d.qpos[3:7]=(math.cos(th/2),0,math.sin(th/2),0); d.qvel[:]=0
            d.qpos[qa]=[0,l[0][0],l[0][1]]*2+[0,l[1][0],l[1][1]]*2+list(q[i]); mujoco.mj_forward(m,d); b=d.qfrc_bias.copy(); f=d.xpos[feet]
            mujoco.mj_jacBody(m,d,J,None,ee); JE=J[2].copy()
            for a in range(4): mujoco.mj_jacBody(m,d,JF[a],None,feet[a])
            row=[]
            for load in (0.,1.):
                tau0=b+JE*load*g; com=(d.subtree_com[0]*M+d.xpos[ee]*load)/(M+load); A=np.stack([np.ones(4),f[:,0],f[:,1]]); w=(M+load)*g
                F=np.linalg.pinv(A)@np.array([w,w*com[0],w*com[1]]); tau=tau0-sum(F[a]*JF[a,2] for a in range(4)); t=tau[va]
                xm=(f[:2,0].mean()+f[2:,0].mean())/2; diag=[]
                for a,c in ((0,3),(1,2)):
                    u=f[c,:2]-f[a,:2]; u/=np.linalg.norm(u); r=com[:2]-f[a,:2]; diag.append(abs(u[0]*r[1]-u[1]*r[0]))
                row+=[com[0]-xm,com[1],max(diag),F.min()/w,F[:2].sum()/w,((t[:12]/np.tile([60,60,90],4))**2).sum(),((t[12:]/np.array([27,27,27,7,7,7]))**2).sum(),abs(t[13]),abs(t[:12]/np.tile([60,60,90],4)).max()]
            dev=2*(abs(l[0][0]-.8)+abs(l[0][1]+1.6)+abs(l[1][0]-.8)+abs(l[1][1]+1.6))
            R.append([i,h,p,sh,err[i],mar[i].min(),mar[i][1],sv[i],dev,min(l[0][1],l[1][1])+2.7677]+row)
    assert abs(tau[3:6]).max()<2 and abs(tau[2])<1e-6,tau[:6]
np.savez(sys.argv[1],R=np.array(R),goals=np.array(goals))
print('ok',len(R),'EE check',np.linalg.norm(d.xpos[ee]-0) and '')
