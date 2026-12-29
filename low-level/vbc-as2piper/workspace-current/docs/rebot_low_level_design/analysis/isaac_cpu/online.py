"""Run the env's OWN sampler + VBC IK with a fixed level base (floor goals excluded) and moving goals: tracking error, stuck share, self contact."""
from common import *
from legged_gym.envs.manip_loco.manip_loco import orientation_error
rmax,d,pay,ind=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
c=AS2RebotCfg(); c.asset.file=c.asset.file.rsplit('/',1)[0]+'/as2rebot_%s.urdf'%sys.argv[5]; assert os.path.exists(c.asset.file.replace('{LEGGED_GYM_ROOT_DIR}',os.getcwd())); c.asset.fix_base_link=True; c.init_state.pos=[0,0,.3244]; c.init_state.origin_perturb_range=0; c.env.episode_length_s=1000
R=c.goal_ee.ranges; R.pos_l=[.35,rmax]; R.delta_orn_r=R.delta_orn_p=R.delta_orn_y=[-d,d]; R.height_above_ground=[.30,1.3]; c.goal_ee.arm_induced_pitch=ind
if 'VLIM' in os.environ: c.control.arm_command_velocity_limit=float(os.environ['VLIM'])
n=48; e=make(c,n,seed=int(os.environ.get('SEED','1'))); _p=e.gym.get_actor_dof_properties(e.envs[0],0); print('OUT applied effort',_p['effort'][12:18],'vel',_p['velocity'][12:18])
if pay:
    for i in range(n):
        p=e.gym.get_actor_rigid_body_properties(e.envs[i],0); p[e.gripper_idx].mass+=pay; e.gym.set_actor_rigid_body_properties(e.envs[i],0,p,recomputeInertia=False)
if 'EFF' in os.environ:   # emulate motor torque limits: shrink the position error so that |kp*e-kd*qd|<=limit, every 5 ms
    from isaacgym import gymtorch
    L=torch.tensor([float(v) for v in os.environ['EFF'].split(',')]); KP_,KD_=c.control.arm_drive_stiffness,c.control.arm_drive_damping
    _step=e.gym.simulate; TQ=[]
    def sim(sm):
        q,v=e.dof_pos[:,12:18],e.dof_vel[:,12:18]; tg=e.arm_position_targets; u=KP_*(tg-q)-KD_*v; TQ.append((u.abs()>L).float().mean(0)); u=u.clamp(-L,L)
        a=torch.zeros_like(e.dof_pos); a[:,-2:]=e.default_dof_pos[-2:]; a[:,12:18]=q+(u+KD_*v)/KP_
        e.gym.set_dof_position_target_tensor(e.sim,gymtorch.unwrap_tensor(a.contiguous())); _step(sm)
    class G:
        def __getattr__(self,k): return sim if k=='simulate' else getattr(G0,k)
    G0=e.gym; e.gym=G()
arm=[i for i,b in enumerate(e.body_names) if b.startswith('rebot')]
A=[];H=[];OO=[];C=[];S_=[]
for k in range(1000):
    e.commands[:]=0; e.step(torch.zeros(n,18))
    if k<100: continue
    er=(e.curr_ee_goal_cart_world-e.ee_pos).norm(dim=-1); o=orientation_error(e.ee_goal_orn_quat,e.ee_orn/e.ee_orn.norm(dim=-1,keepdim=True)).norm(dim=-1)
    A.append(er.clone()); hold=(e.goal_timer>=e.traj_timesteps+15); H.append(hold.clone()); OO.append(o.clone()); B_=globals().setdefault('B_',[]); B_.append((e.contact_forces.norm(dim=-1)>1).float().mean(0)); C.append((e.contact_forces[:,arm].norm(dim=-1)>1).any(1)); S_.append((400*(e.arm_position_targets-e.dof_pos[:,12:18])).abs()[:,1]>27)
A=torch.stack(A);H=torch.stack(H);OO=torch.stack(OO);C=torch.stack(C);S_=torch.stack(S_)
bb=torch.stack(B_).mean(0); print('OUT contact by body',sys.argv[5:],{e.body_names[i]:round(bb[i].item(),2) for i in range(len(bb)) if bb[i]>.005})
print('OUT rmax %.2f d %.2f pay %g ind %.2f | moving+hold err mm mean %.1f p95 %.1f | hold median %.1f mean %.1f p95 %.1f share>50mm %.1f%% | orient med %.1fdeg | self/pack contact time %.1f%% | J2 sat time %.1f%%'%(rmax,d,pay,ind,1e3*A.mean(),1e3*A.quantile(.95),1e3*A[H].median(),1e3*A[H].mean(),1e3*A[H].quantile(.95),100*(A[H]>.05).float().mean(),57.3*OO[H].median(),100*C.float().mean(),100*S_.float().mean()))

if 'EFF' in os.environ: print('OUT limited share per joint',torch.stack(TQ[400:]).mean(0).numpy().round(3))
