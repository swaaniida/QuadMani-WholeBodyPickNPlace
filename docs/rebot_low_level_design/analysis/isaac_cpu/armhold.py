from common import *
from legged_gym.envs.manip_loco.manip_loco import orientation_error
rob,kp,kd,pay,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5])
c=AS2RebotCfg() if rob=='rebot' else AS2HeadOrinCfg()
c.asset.fix_base_link=True; c.control.arm_drive_stiffness=kp; c.control.arm_drive_damping=kd; c.env.teleop_mode=False; c.env.episode_length_s=1000
c.init_state.pos=[0,0,.3244]; c.init_state.origin_perturb_range=0
n=48; e=make(c,n,seed=seed)
if pay:
    for i in range(n):
        p=e.gym.get_actor_rigid_body_properties(e.envs[i],0); p[e.gripper_idx].mass+=pay; e.gym.set_actor_rigid_body_properties(e.envs[i],0,p,recomputeInertia=False)
r=c.goal_ee.ranges; rng=np.random.default_rng(seed); G=[]
cz=c.goal_ee.sphere_center.z_invariant_offset; cx=c.goal_ee.sphere_center.x_offset
while len(G)<n:
    l,p,y=rng.uniform(.35,.65),rng.uniform(-.8,1.0),rng.uniform(-1,1); z=cz+l*np.sin(p); x=cx+l*np.cos(p)*np.cos(y); yy=l*np.cos(p)*np.sin(y)
    if z<.30 or (x<.36 and abs(yy)<.14 and z<.5): continue
    G.append((l,p,y))
G=torch.tensor(G,dtype=torch.float); e.cfg.env.teleop_mode=True
eff=torch.tensor(e.gym.get_actor_dof_properties(e.envs[0],0)['effort'][12:18])
E_=[];O=[];T=[]
for k in range(300):
    e.commands[:]=0; e.curr_ee_goal_sphere[:]=G; e.ee_goal_orn_delta_rpy.zero_(); e._update_curr_ee_goal(); e.step(torch.zeros(n,18))
    E_.append((e.curr_ee_goal_cart_world-e.ee_pos).norm(dim=-1).clone()); O.append(orientation_error(e.ee_goal_orn_quat,e.ee_orn/e.ee_orn.norm(dim=-1,keepdim=True)).norm(dim=-1).clone())
    T.append((kp*(e.arm_position_targets-e.dof_pos[:,12:18])).abs().clone())
E_=torch.stack(E_);O=torch.stack(O);T=torch.stack(T); f=E_[-50:].mean(0); o=O[-50:].mean(0)
ok=o<.15
print('OUT %s kp%g kd%g pay%g: err mm med %.1f mean(reach) %.1f p95 %.1f | orient deg med %.2f | reach %d/%d | ptp mm max %.2f | tau mean %s max %s | sat frac hold %s start %s'%(rob,kp,kd,pay,1e3*f.median(),1e3*f[ok].mean(),1e3*f[ok].quantile(.95),57.3*o.median(),ok.sum(),n,1e3*(E_[-50:].max(0)[0]-E_[-50:].min(0)[0])[ok].max(),T[-50:].mean((0,1)).numpy().round(1),T[-50:].amax((0,1)).numpy().round(1),(T[-50:]>eff).float().mean((0,1)).numpy().round(2),(T[:50]>eff).float().mean((0,1)).numpy().round(2)))
