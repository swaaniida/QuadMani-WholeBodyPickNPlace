"""Noise-free grid on the HW2 model for every policy: leg friction x yaw command x forward speed x goal. usage: grid.py out.npz terrain delay name=ckpt ..."""
import sys
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
import torch,numpy as np
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
out,ter,delay=sys.argv[1],sys.argv[2],int(sys.argv[3]); F=[0.,.5,1.]; Y=[.3,-.3,.6,-.6,1.,-1.]; V=[0.,.4]; rep=2
cz=.4494169024; fl=lambda r,y,z=.05:(r,float(-np.arcsin((cz-z)/r)),y); G=[(.45,.5,0.),(.6,.3,.6),(.6,.3,-.6),(.65,0.,0.),fl(.52,0.),fl(.65,0.),fl(.6,.7),fl(.6,-.7)]
C=[(f,y,v,g) for f in F for y in Y for v in V for g in range(8) for _ in range(rep)]; N=len(C)
cfg,tr=configs(options('B0',dict(num_envs=N,terrain=ter,arm_ik='gravity',arm_drive='mit',wrist_camera=1,leg_friction=1.)),5)
for k in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+k,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
if ter=='mixed': cfg.terrain.num_rows=cfg.terrain.num_cols=6; cfg.terrain.border_size=10
env=make_env(cfg,5,'cpu'); assert abs(cfg.goal_ee.sphere_center.z_invariant_offset-cz)<1e-6; m=build_model(tr,'cpu'); m.eval(); env._resample_commands=lambda i:None
env.leg_friction[:]=torch.tensor([c[0] for c in C])[:,None]; cmd=torch.tensor([[c[2],0.,c[1]] for c in C]); goal=torch.tensor([G[c[3]] for c in C],dtype=torch.float); st=env.init_end_ee_sphere.expand(N,3); D=[]; ct=env._compute_torques
def torq(a): t=ct(a); D.append((t[:,:12].abs()>.97*env.torque_limits[:12]).float().mean(1)); return t
env._compute_torques=torq; R=dict(C=np.array(C))
for item in sys.argv[4:]:
    name,ck=item.split('='); sd=torch.load(ck,map_location='cpu')['model_state_dict']; mine=m.state_dict(); bad=[k for k in mine if k not in sd or sd[k].shape!=mine[k].shape]+[k for k in sd if k not in mine]; assert all(k.startswith('critic') for k in bad),bad; print('critic weights not loaded',len(bad)); m.load_state_dict({k:v for k,v in sd.items() if k not in bad},strict=not bad); torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps=10**9 if delay else 0; fell=torch.zeros(N,dtype=torch.bool); L=[]; D.clear()
    with torch.no_grad():
        for i in range(550):
            env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=st+min(max((i*env.dt-1)/3,0),1)*(goal-st); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal(); env.step(m.act_inference(env.get_observations(),hist_encoding=True)); fell|=env.reset_buf.bool()
            if i>=250: _,p,_=euler_from_quat(env.base_quat); L.append(torch.stack([env.base_ang_vel[:,2],env.base_lin_vel[:,0],(env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1)*1e3,57.3*p,env.root_states[:,2]-env._termination_ground_height(),torch.stack(D).mean(0)],1).numpy().copy())
            D.clear()
    R[name]=np.stack(L).astype(np.float32); R[name+'_fell']=fell.numpy(); print(name,'fell',int(fell.sum()),flush=True)
np.savez_compressed(out,**R)
