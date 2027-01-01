"""Floor goals lower than the 5 cm used in the videos: EE error, lowest finger point above the ground, lean, shoulder margin, finger contact."""
import isaacgym, sys, struct, numpy as np, torch
from isaacgym.torch_utils import quat_apply
from as2rebot import evaluate as E, run
inner = run.make_env; P=[(.01,.35),(.01,.45),(.02,.35),(.02,.45),(.02,.55),(.03,.45),(.03,.55),(.05,.45)]; log=[]; W=("stand","forward_0.4")
E.COMMANDS = {k:v for k,v in E.COMMANDS.items() if k in W} if isinstance(E.COMMANDS,dict) else E.COMMANDS
def goals(cz): return [('air' if i<6 else 'floor', float(np.hypot(d,cz-z)), float(-np.arcsin((cz-z)/np.hypot(d,cz-z))),0.) for i,(z,d) in enumerate(P)]
E.goals = goals
def verts(n):
    b=open('/data/team/users/suhwan/vbc-as2piper/low-level-as2rebot/resources/robots/as2rebot/meshes/'+n,'rb').read(); k=struct.unpack('<I',b[80:84])[0]
    return np.unique(np.frombuffer(b[84:84+50*k],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]))['v'].reshape(-1,3),axis=0)
def make_env(cfg, seed, device):
    env=inner(cfg,seed,device); step=env.step; I=env.body_names_to_idx
    F=[(I['rebot_finger_%s_link'%s],torch.tensor(np.concatenate([verts('%s_finger_%s.stl'%(s,p)) for p in ('front','mid')]),dtype=torch.float)) for s in ('left','right')]
    def wrapped(a):
        r=step(a); q=env.base_quat; p=torch.asin((2*(q[:,3]*q[:,1]-q[:,2]*q[:,0])).clamp(-1,1))*57.3; low=[]; cf=0
        for i,v in F:
            s=env.rigid_body_state[:,i]; n=len(s); w=quat_apply(s[:,None,3:7].expand(n,len(v),4).reshape(-1,4),v[None].expand(n,-1,-1).reshape(-1,3)).view(n,-1,3)+s[:,None,:3]; low.append(w[...,2].min(1)[0]); cf=cf+env.contact_forces[:,i].norm(dim=-1)
        e=env.rigid_body_state[:,I['rebot_end_link']]; ax=quat_apply(e[:,3:7],torch.tensor([[1.,0,0]]).expand(len(e),3))
        log.append(torch.stack([p,(env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1)*1e3,env.dof_pos[:,13],env.reset_buf.float(),env.ee_pos[:,2],torch.minimum(*low),cf,torch.asin(-ax[:,2].clamp(-1,1))*57.3],1).cpu().clone()); return r
    env.step=wrapped; env.goal_log=[]; make_env.env=env; return env
run.make_env=make_env
if __name__=='__main__':
    sys.argv[0]='run'; run.main(); x=torch.stack(log).numpy(); g=make_env.env.curr_ee_goal_cart_world; o=make_env.env.env_origins; print('GOALZ',[round(float(v),3) for v in (g[:,2]-o[:,2])[:32:4]]); assert x.shape[1]==64; C=list(E.COMMANDS); n=len(P); rep=x.shape[1]//(n*len(C)); print('ROWS',x.shape,C,rep)
    for c in W:
        b=C.index(c)*n*rep
        for i,(z,d) in enumerate(P):
            v=x[260:,b+rep*i:b+rep*(i+1)]; m=v.reshape(-1,8).mean(0)
            print('LOW %-11s goal %1.0f cm d %2.0f | ee err %5.1f mm | ee height %4.1f cm finger lowest %5.1f cm (min %5.1f) | finger contact %3.0f%% | lean %4.1f J2margin %4.1f | gripper down %3.0f deg | resets %d'%(c,z*100,d*100,m[1],m[4]*100,m[5]*100,v[...,5].min()*100,100*(v[...,6]>1).mean(),m[0],57.3*(m[2]+3.14),m[7],x[:,b+rep*i:b+rep*(i+1),3].sum()))
