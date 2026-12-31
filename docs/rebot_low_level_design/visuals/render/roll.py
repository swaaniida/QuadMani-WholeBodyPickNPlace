"""Record real simulated motion of one policy. usage: roll.py checkpoint delay out.npz"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals
ck,delay,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]
cases=[('stand',0,0,4),('stand',0,0,3),('forward_0.4',.4,0,4),('forward_0.4',.4,0,3),('turn_0.6',0,.6,3),('forward_0.8',.8,0,5)]; rep=4; N=len(cases)*rep
cfg,tr=configs(options('B0',dict(num_envs=N)),1)
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval()
G=goals(cfg.goal_ee.sphere_center.z_invariant_offset)
cmd=torch.tensor([[c[1],0.,c[2]] for c in cases]).repeat_interleave(rep,0); goal=torch.tensor([G[c[3]][1:] for c in cases],dtype=torch.float).repeat_interleave(rep,0)
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids]); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=10**9 if delay else 0
start=env.init_end_ee_sphere.expand(N,3); fell=torch.zeros(N,dtype=torch.bool); R=[]
with torch.no_grad():
    for i in range(int(9/env.dt)):
        t=min(max((i*env.dt-1)/3,0),1); env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+t*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        st=torch.cat([env.root_states[:,:7],env.dof_pos,env.curr_ee_goal_cart_world,env.ee_pos,env.contact_forces[:,env.feet_indices].norm(dim=-1),fell[:,None].float()],1).clone()
        R.append(st); env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
np.savez(out,x=torch.stack(R).numpy(),cases=np.array(['%s|%s'%(c[0],G[c[3]][0]) for c in cases]),rep=rep,dt=env.dt,dof=np.array(env.dof_names),origin=env.env_origins.numpy(),fell=fell.numpy())
print('ROLL',ck.split('/')[-2:],{('%s|%s'%(c[0],G[c[3]][0])):fell[k*rep:(k+1)*rep].tolist() for k,c in enumerate(cases)})
