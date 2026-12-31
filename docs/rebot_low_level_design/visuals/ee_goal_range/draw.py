"""Draw EE goals with the training code's own functions (robot level at its nominal height). usage: draw.py vbc|rebot out.npz"""
import sys,types
import isaacgym
if sys.argv[1]=='vbc': m=types.ModuleType('pydelatin'); m.Delatin=None; sys.modules['pydelatin']=m   # terrain meshing only, not used here
import torch,numpy as np
which,out=sys.argv[1:3]
from legged_gym.envs.manip_loco.manip_loco import ManipLoco
if which=='vbc':
    from legged_gym.envs.manip_loco.b1z1_config import B1Z1RoughCfg as C
    cfg=C(); H=cfg.rewards.base_height_target
else:
    from as2rebot.configs import configs,options
    cfg,_=configs(options('V',dict(leg_box='yaw')),1); H=cfg.rewards.base_height_target
torch.manual_seed(0); N=20000; g=cfg.goal_ee
class E(ManipLoco):
    def __init__(s): pass
    def _termination_ground_height(s): return torch.zeros(N)
e=E.__new__(E); T=lambda v: torch.tensor(v,dtype=torch.float)
e.cfg=cfg; e.device='cpu'; e.num_envs=N; c=g.sphere_center
from legged_gym.utils.helpers import class_to_dict
e.goal_ee_ranges=class_to_dict(g.ranges); e.num_collision_check_samples=g.num_collision_check_samples
e.collision_check_t=torch.linspace(0,1,g.num_collision_check_samples)[None,None,:]
e.collision_lower_limits=T(g.collision_lower_limits); e.collision_upper_limits=T(g.collision_upper_limits); e.underground_limit=g.underground_limit
if which=='rebot': e.leg_box_lower=T(g.leg_box_lower); e.leg_box_upper=T(g.leg_box_upper); e.arm_base_offset=T(cfg.asset.arm_base_offset).repeat(N,1)
q=T([0,0,0,1]).repeat(N,1); e.base_quat=q; e.base_yaw_quat=q; e.base_pos=T([0,0,H]).repeat(N,1); e.root_states=torch.cat([e.base_pos,q,torch.zeros(N,6)],1)
e.env_origins=torch.zeros(N,3); e.floor_goal=torch.zeros(N,dtype=torch.bool); e.ee_goal_center_offset=T([c.x_offset,c.y_offset,c.z_invariant_offset]).repeat(N,1)
e.init_start_ee_sphere=T(g.ranges.init_pos_start)[None]; e.init_end_ee_sphere=T(g.ranges.init_pos_end)[None]
for n in ('ee_goal_sphere','ee_start_sphere','ee_goal_cart','ee_goal_orn_delta_rpy'): setattr(e,n,torch.zeros(N,3))
e.goal_timer=torch.zeros(N); ids=torch.arange(N); e._resample_ee_goal(ids,is_init=True)
P=[];O=[];K=[];R=[]; raw=[]
for i in range(20):
    before=e.ee_goal_sphere.clone(); e._resample_ee_goal(ids.clone())
    if i>=12:
        P.append(e.ee_goal_sphere.clone()); O.append(e.ee_goal_orn_delta_rpy.clone()); K.append((e.ee_goal_sphere==before).all(1)); R.append(e._collision_check(ids)&~K[-1])
        s0=e.ee_goal_sphere.clone(); st=e.ee_start_sphere.clone(); e.ee_start_sphere=s0.clone(); e._resample_ee_goal_sphere_once(ids); raw.append(e._collision_check(ids)); e.ee_goal_sphere=s0; e.ee_start_sphere=st
P=torch.cat(P); O=torch.cat(O); s=P; x=torch.stack([s[:,0]*s[:,1].cos()*s[:,2].cos(),s[:,0]*s[:,1].cos()*s[:,2].sin(),s[:,0]*s[:,1].sin()],1)+e._get_ee_goal_spherical_center()[0]
pitch=-s[:,1]+g.arm_induced_pitch+O[:,1]; yaw=s[:,2]+O[:,2]
z=x[:,2]; f=lambda m:round(float(m.float().mean())*100,1)
print(which,'H',H,'n',len(x),'| first draw rejected %.1f%%'%f(torch.cat(raw)),'| kept old goal %.2f%%'%f(torch.cat(K)),'| accepted although rejected %.2f%%'%f(torch.cat(R)))
print('  x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f'%tuple(v for k in range(3) for v in (x[:,k].min(),x[:,k].max())), 'median z %.2f'%z.median())
print('  share z<.15 %.1f | .15-.4 %.1f | .4-.7 %.1f | >.7 %.1f'%(f(z<.15),f((z>=.15)&(z<.4)),f((z>=.4)&(z<.7)),f(z>=.7)),'| z/H:',[f((z/H>=a)&(z/H<b)) for a,b in ((-1,.3),(.3,1),(1,2),(2,9))])
np.savez(out,x=x.numpy(),pitch=pitch.numpy(),yaw=yaw.numpy(),sph=P.numpy(),H=H)
