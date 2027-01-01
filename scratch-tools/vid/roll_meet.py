"""Posture of a policy on flat ground, nominal robot. usage: roll2.py checkpoint out.npz delay(0/1). Uses the current source, so the arm drive, gravity compensation and camera of the checkpoint apply"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals,setup_differences
ck,out=sys.argv[1:3]; late=int(sys.argv[3]); d=torch.load(ck,map_location='cpu'); opt=d.get('options') or options('G',dict(iterations=5000)); opt={**options('V'),**opt}
cases=[("stand",0,0,.05),("walk",.4,0,.05)]; rep=4; N=len(cases)*rep
opt['num_envs']=N; opt['terrain']='flat'; cfg,tr=configs(opt,1)
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset); RL=float(np.hypot(.40,CZ-.02)); rad=lambda h: RL+(.62-RL)*min(max((h-.02)/.88,0),1); sph=lambda h:(rad(h),float(np.arcsin(np.clip((h-CZ)/rad(h),-1,1))),0.); cmd=torch.tensor([[c[1],0.,c[2]] for c in cases]).repeat_interleave(rep,0).float(); goal=torch.tensor([sph(c[3]) for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=10**9 if late else 0; print("ARM",{k:opt.get(k) for k in ("arm_drive","arm_ik","wrist_camera","leg_friction","critic_state","delay_from")},"arm Kp",env.arm_stiffness[0].tolist() if hasattr(env,"arm_stiffness") else cfg.control.arm_drive_stiffness)
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]; hts=[]
with torch.no_grad():
    for i in range(int(11/env.dt)):
        T=i*env.dt; w=min(max((T-3.5)/5,0),1); h=.9-.88*(10*w**3-15*w**4+6*w**5); top=torch.tensor(sph(h),dtype=torch.float).expand(N,3); u=min(max((T-.5)/2,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+u*(top-start); hts.append(h); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        rp=env._get_body_orientation()[:,:2]*57.2958
        R.append(torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),rp],1).clone())
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
x=torch.stack(R); n=env.dof_pos.shape[1]; dof=list(env.dof_names); np.savez(out,x=x.numpy(),dof=np.array(dof),fell=fell.numpy(),origin=env.env_origins.numpy(),h=np.array(hts),dt=env.dt)
