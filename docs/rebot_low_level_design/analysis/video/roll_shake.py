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
env=make_env(cfg,1,'cpu'); 
import os
V=os.environ.get('VAR','base').split('+')
for v in V:
    k,_,val=v.partition('=')
    if k=='int': env.arm_ik.integral_gain=float(val)
    elif k=='grav0': env.arm_gravity=False
    elif k=='lim': env.arm_ik.lower=env.arm_ik.lower.clone(); env.arm_ik.lower[1]+=float(val)
    elif k=='ff': env.arm_feedforward=True
    elif k=='ffgoal':                       # cancel only the lag of the commanded motion, not the body's own motion
        env.arm_feedforward=True; inner_step=env.arm_ik.step
        import isaacgym.torch_utils as U
        prev={}
        def only_goal(pos,jac,err,twist=None):
            g=env.curr_ee_goal_cart.clone(); r=(g-prev.get('g',g))/env.dt; prev['g']=g; r[r.norm(dim=1)>2.]=0.
            tw=torch.zeros_like(twist); tw[:,:3]=U.quat_apply(env.base_yaw_quat,r); return inner_step(pos,jac,err,tw)
        env.arm_ik.step=only_goal
    elif k=='freeze':                       # integrate only while the goal stands still
        inner2=env.arm_ik.step; prev2={}; gain=env.arm_ik.integral_gain
        def frozen(pos,jac,err,twist=None):
            g=env.curr_ee_goal_cart.clone(); still=((g-prev2.get('g',g)).norm(dim=1)/env.dt<.02).float()[:,None]; prev2['g']=g; env.arm_ik.integral_gain=gain*still; return inner2(pos,jac,err,twist)
        env.arm_ik.step=frozen
    elif k=='mj': MJ=True
    elif k=='kp':                           # same damping, softer arm
        from isaacgym import gymapi
        s=float(val)
        for ee,aa in zip(env.envs,env.actor_handles):
            pr=env.gym.get_actor_dof_properties(ee,aa); pr['stiffness'][12:18]*=s; env.gym.set_actor_dof_properties(ee,aa,pr)
        env.arm_stiffness=env.arm_stiffness*s; env.arm_ik.lag=env.arm_ik.lag/s; env.arm_ik.integral_limit=env.arm_ik.integral_limit/s
    elif k=='filt':                         # goal passed through a critically damped second-order filter
        inner3=env._corrected_ik; st={}; tau=float(val)
        def filt(dpos,drot):
            g=env.curr_ee_goal_cart.clone(); y=st.get('y',g.clone()); v=st.get('v',torch.zeros_like(g)); far=(g-y).norm(dim=1)>.3; y[far]=g[far]; v[far]=0
            for _ in range(4):
                h_=env.dt/4; v=v+h_*((g-y)/tau**2-2*v/tau); y=y+h_*v
            st['y'],st['v']=y,v; import isaacgym.torch_utils as U
            return inner3(dpos+U.quat_apply(env.base_yaw_quat,y-g),drot)
        env._corrected_ik=filt
    elif k in('hl','slow','step'): pass
    elif k=='mass': env.arm_masses=env.arm_masses*float(val)
    else: assert k=='base',k
print('VARIANT',V,env.arm_ik.integral_gain,env.arm_gravity,'stiff',env.arm_stiffness,'lag',env.arm_ik.lag)
m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset); LOWZ=float(os.environ.get("LOWZ",".02")); import math; HLV=dict(v.split('=') for v in os.environ.get('VAR','base').split('+') if v.startswith(('hl=','slow=','step='))); DIST=float(os.environ.get("DIST",".40")); RL=float(np.hypot(DIST,CZ-LOWZ)); rad=lambda h: RL+(.62-RL)*min(max((h-LOWZ)/(.9-LOWZ),0),1); sph=lambda h:(rad(h),float(np.arcsin(np.clip((h-CZ)/rad(h),-1,1))),0.); cmd=torch.tensor([[c[1],0.,c[2]] for c in cases]).repeat_interleave(rep,0).float(); goal=torch.tensor([sph(c[3]) for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=10**9 if late else 0; print("ARM",{k:opt.get(k) for k in ("arm_drive","arm_ik","wrist_camera","leg_friction","critic_state","delay_from")},"arm Kp",env.arm_stiffness[0].tolist() if hasattr(env,"arm_stiffness") else cfg.control.arm_drive_stiffness)
HS=dict(h=.9,k=-1)
def hl_goal(T):
    p=float(HLV['hl']); k=int((T-3.5)/p+1e-6) if T>=3.5 else -1
    if k!=HS['k']:
        HS['k']=k; rest=HS['h']-LOWZ; st=float(HLV.get('step','.03')); HS['h']-=min(st,rest*float(HLV['slow'])) if 'slow' in HLV else min(st,rest)
    return HS['h']
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]; hts=[]
with torch.no_grad():
    for i in range(int(13/env.dt)):
        T=i*env.dt; w_=min(max((T-3.5)/5,0),1); w_=(10*w_**3-15*w_**4+6*w_**5) if 'mj' in V else w_; h=hl_goal(T) if HLV else .9-(.9-LOWZ)*w_; top=torch.tensor(sph(h),dtype=torch.float).expand(N,3); u=min(max((T-.5)/2,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+u*(top-start); hts.append(h); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        rp=env._get_body_orientation()[:,:2]*57.2958
        R.append(torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),rp],1).clone())
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
x=torch.stack(R);  n=env.dof_pos.shape[1]; dof=list(env.dof_names); np.savez(out,x=x.numpy(),dof=np.array(dof),fell=fell.numpy(),origin=env.env_origins.numpy(),h=np.array(hts),dt=env.dt)
