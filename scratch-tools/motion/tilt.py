"""Posture of a policy on flat ground, nominal robot. usage: pose.py checkpoint out.npz"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals,setup_differences
ck,out=sys.argv[1:3]; d=torch.load(ck,map_location='cpu'); opt=d.get('options') or options('G',dict(iterations=5000)); opt={**options('V'),**opt}
off=[float(v) for v in sys.argv[3].split(',')]; GO=[(.35,0.,.05),(.55,0.,.05),(.45,0.,.35)]; cases=[(n,v,o,q) for o in off for n,v in (('stand',0),('0.4',.4),('0.8',.8)) for q in GO]; rep=8; N=len(cases)*rep
opt['num_envs']=N; opt['terrain']='flat'; cfg,tr=configs(opt,1)
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset); sph=lambda g:(float(np.hypot(g[0],g[2]-CZ)),float(np.arctan2(g[2]-CZ,g[0])),g[1]); cmd=torch.tensor([[c[1],0.,0.] for c in cases]).repeat_interleave(rep,0).float(); goal=torch.tensor([sph(c[3]) for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=0
OFF=torch.tensor([c[2] for c in cases]).repeat_interleave(rep)/57.2958; true=env._get_body_orientation; import types
def seen(return_yaw=False):
    r=true(return_yaw)
    if RAMP[0]>0 and not return_yaw: r=r.clone(); r[:,1]-=OFF*RAMP[0]
    return r
RAMP=[0.]; env._get_body_orientation=seen
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]
with torch.no_grad():
    for i in range(int(9/env.dt)):
        t=min(max((i*env.dt-1)/3,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+t*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        RAMP[0]=t; rp=true()[:,:2]*57.2958
        R.append(torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),rp,env.base_lin_vel,env.base_ang_vel,env.torques[:,:12],env.dof_vel],1).clone())
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
x=torch.stack(R); n=env.dof_pos.shape[1]; dof=list(env.dof_names); np.savez(out,x=x.numpy(),dof=np.array(dof),fell=fell.numpy(),origin=env.env_origins.numpy(),dt=env.dt)
y=x[-200:]; J2=dof.index('rebot_joint2'); lim=torch.tensor([60.,60.,90.]*4)
for k,c in enumerate(cases):
    s=slice(k*rep,(k+1)*rep); z=y[:,s]; ok=~fell[s]; e=(z[...,7+n:10+n]-z[...,10+n:13+n]).norm(dim=-1)*1000; b=17+n
    if not ok.any(): print('R',ck.split('/')[-1],c[0],c[3][0],c[3][2],c[2],'ALLFELL'); continue
    z=z[:,ok]; e=e[:,ok]; tq=z[...,b+8:b+20]; dv=z[...,b+20:b+20+n]; lv=z[...,b+2:b+5]; av=z[...,b+5:b+8]
    legs=[dof.index(q) for q in dof if q[:3] in ('FL_','FR_','RL_','RR_')]
    print('R',ck.split('/')[-1],c[0],c[3][0],c[3][2],c[2],'pitch %.1f'%z[...,b+1].mean(),'h %.3f'%z[...,2].mean(),'EE %.0f'%e.mean(),'J2lim %.0f'%((z[...,7+J2]<-3.04).float().mean()*100),'vx %.2f'%lv[...,0].mean(),'yaw %.2f'%av[...,2].abs().mean(),'effort %.4f'%((tq/lim)**2).sum(-1).mean(),'power %.0f'%(tq*dv[...,legs]).abs().sum(-1).mean(),'shake %.2f'%av[...,:2].norm(dim=-1).mean(),'fell %d'%fell[s].sum(),flush=True)
