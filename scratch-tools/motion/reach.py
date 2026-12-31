"""Posture of a policy on flat ground, nominal robot. usage: pose.py checkpoint out.npz"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals,setup_differences
ck,out=sys.argv[1:3]; d=torch.load(ck,map_location='cpu'); opt=d.get('options') or options('G',dict(iterations=5000)); opt={**options('V'),**opt}
DS=[.25,.35,.45,.55]; YS=[0.,.6]; cases=[(n,v,0,(x,y)) for n,v in (('stand',0),('walk0.4',.4)) for y in YS for x in DS]; rep=4; N=len(cases)*rep
opt['num_envs']=N; opt['terrain']='flat'; cfg,tr=configs(opt,1)
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset); sph=lambda g:(float(np.hypot(g[0],CZ-.05)),-float(np.arctan2(CZ-.05,g[0])),g[1]); cmd=torch.tensor([[c[1],0.,c[2]] for c in cases]).repeat_interleave(rep,0).float(); goal=torch.tensor([sph(c[3]) for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=0
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]
with torch.no_grad():
    for i in range(int(9/env.dt)):
        t=min(max((i*env.dt-1)/3,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+t*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        rp=env._get_body_orientation()[:,:2]*57.2958
        R.append(torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),rp],1).clone())
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
x=torch.stack(R); n=env.dof_pos.shape[1]; dof=list(env.dof_names); np.savez(out,x=x.numpy(),dof=np.array(dof),fell=fell.numpy(),origin=env.env_origins.numpy(),dt=env.dt)
y=x[-200:]; J=[dof.index('rebot_joint2')] if 'rebot_joint2' in dof else [k for k,v in enumerate(dof) if 'joint2' in v]
for k,c in enumerate(cases):
    z=y[:,k*rep:(k+1)*rep]; e=(z[...,7+n:10+n]-z[...,10+n:13+n]).norm(dim=-1)*1000; j=z[...,7+J[0]]
    print('%-11s %-8s distance %.2f m side %2.0f deg | pitch %5.1f EE %4.0f mm | J2 at limit %3.0f%% | fell %d'%(ck.split('/')[-1],c[0],c[3][0],c[3][1]*57.3,z[...,18+n].mean(),e.mean(),(j<-3.04).float().mean()*100,fell[k*rep:(k+1)*rep].sum()),flush=True)
