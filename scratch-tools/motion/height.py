"""Posture of a policy on flat ground, nominal robot. usage: pose.py checkpoint out.npz"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals,setup_differences
ck,out=sys.argv[1:3]; d=torch.load(ck,map_location='cpu'); opt=d.get('options') or options('G',dict(iterations=5000)); opt={**options('V'),**opt}
HS=[.05,.15,.25,.35,.5,.7,.9]; cases=[(n,v,0,h) for n,v in (('stand',0),('forward_0.4',.4)) for h in HS]; rep=4; N=len(cases)*rep
opt['num_envs']=N; opt['terrain']='flat'; cfg,tr=configs(opt,1)
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset); sph=lambda h:(.62,float(np.arcsin(np.clip((h-CZ)/.62,-1,1))),0.); cmd=torch.tensor([[c[1],0.,c[2]] for c in cases]).repeat_interleave(rep,0).float(); goal=torch.tensor([sph(c[3]) for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=0
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]
with torch.no_grad():
    for i in range(int(9/env.dt)):
        t=min(max((i*env.dt-1)/3,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+t*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        rp=env._get_body_orientation()[:,:2]*57.2958
        R.append(torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),rp],1).clone())
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
x=torch.stack(R); n=env.dof_pos.shape[1]; dof=list(env.dof_names); np.savez(out,x=x.numpy(),dof=np.array(dof),fell=fell.numpy(),origin=env.env_origins.numpy(),dt=env.dt)
feet=[env.body_names[i][:2] if hasattr(env,'body_names') else k for i,k in zip(env.feet_indices.tolist(),range(4))]
y=x[-200:]; name=ck.split('/')[-1]
for k,c in enumerate(cases):
    s=slice(k*rep,(k+1)*rep); z=y[:,s]; e=(z[...,7+n:10+n]-z[...,10+n:13+n]).norm(dim=-1).mean()*1000; F=z[...,13+n:17+n].mean((0,1)); rr=z[...,7+dof.index('RR_calf_joint')]; rl=z[...,7+dof.index('RL_calf_joint')]
    J2=z[...,7+[i for i,k in enumerate(dof) if 'joint2' in k][0]].mean(); H=(env.root_states[s,2]).mean()
    print('%-13s %-12s h%.2f pitch %6.1f roll %6.1f EE %4.0f mm  knee RL %.2f RR %.2f  feet N %s fell %d'%(name,c[0],c[3],z[...,18+n].mean(),z[...,17+n].mean(),e,rl.mean(),rr.mean(),F.round().tolist(),fell[s].sum()),'J2 %.2f bodyH %.3f'%(J2,H),flush=True)
print('feet order',env.feet_indices.tolist(),feet)
