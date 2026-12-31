"""vt.py for reBot policies trained with the current code: the robot, arm control and arm gains come from the options saved in the checkpoint."""
import argparse, sys, os, time
p=argparse.ArgumentParser(); p.add_argument('--robot'); p.add_argument('--ckpt',nargs='+'); p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]); p.add_argument('--mode',default='fixed')
p.add_argument('--repeat',type=int,default=4); p.add_argument('--seconds',type=float,default=12.); p.add_argument('--out'); p.add_argument('--envs',type=int,default=96); p.add_argument('--arm'); p.add_argument('--orn',type=float); p.add_argument('--ep',type=float,default=10000.); p.add_argument('--tag',default=''); p.add_argument('--delay',type=int,default=1); p.add_argument('--fric',type=float,default=0.); p.add_argument('--forward',action='store_true'); a=p.parse_args(); a.robot='cur'; assert len(a.ckpt)==1
import isaacgym
from isaacgym import gymapi, gymutil, gymtorch
import numpy as np, torch
import legged_gym, rsl_rl
print('CODE', legged_gym.__file__, rsl_rl.__file__); assert '/scratchpad/' in legged_gym.__file__ and '/scratchpad/' in rsl_rl.__file__
import legged_gym.envs
from legged_gym.envs.manip_loco.manip_loco import ManipLoco, euler_from_quat, orientation_error
from isaacgym.torch_utils import quat_rotate_inverse
from legged_gym.utils.helpers import class_to_dict, set_seed
from rsl_rl.modules import ActorCritic
COM={'stand':(0.,0.),'forward_0.4':(.4,0.),'forward_0.8':(.8,0.),'backward_0.4':(-.4,0.),'turn_0.6':(0.,.6),'forward_turn':(.4,.6)}
from as2rebot.configs import configs,options
from as2rebot.run import make_env,build_model
D0=torch.load(a.ckpt[0],map_location='cpu'); opt=dict(D0.get('options') or options('B0',dict(arm_ik=a.arm))); opt=options('B0',{k:v for k,v in opt.items() if v is not None}); opt.update(terrain='flat',leg_friction=1.,num_envs=1)
if a.arm: opt['arm_ik']=a.arm
print('OPT',{k:opt.get(k) for k in ('arm_ik','arm_drive','wrist_camera','critic_state','delay_from','leg_box','orientation','payload')},'fric',a.fric,'delay',a.delay)
cfg,TR=configs(opt,a.seeds[0])
# goals: reBot values of evaluate.py; other robots by proportional position inside their own feasible radius range
RC,RL=.3244069024+.12501,(.35,.70); SMAX=np.sin(np.pi/2.5)
AIR=[(.45,.5,0.),(.60,.3,.6),(.60,.3,-.6),(.65,0.,0.)]; FLOOR=[(.52,0.),(.65,0.),(.60,.7),(.60,-.7)]
center=cfg.goal_ee.sphere_center.z_invariant_offset; L=cfg.goal_ee.ranges.pos_l; zf=.05*center/RC
def lin(r,s,d): return d[0]+(r-s[0])/(s[1]-s[0])*(d[1]-d[0])
fl=lambda c,z,l:(max(l[0],(c-z)/SMAX),l[1])
G=[('air',lin(r,RL,L),e,y) for r,e,y in AIR]+[('floor',)+(lambda q:(q,-float(np.arcsin((center-zf)/q))))(lin(r,fl(RC,.05,RL),fl(center,zf,L)))+(y,) for r,y in FLOOR]
print('GOALS centre %.3f floor z %.3f'%(center,zf)); [print('  ',g[0],np.round(g[1:],3)) for g in G]
cases=[(c,g) for c in COM for g in range(8)]; fixed=a.mode=='fixed'; n=len(cases)*a.repeat if fixed else a.envs
cfg.env.num_envs=n; cfg.env.observe_gait_commands=True; cfg.env.stop_update_goal=False; cfg.env.episode_length_s=a.ep; cfg.env.teleop_mode=fixed
for f in ('friction','base_mass','base_com','motor','gripper_mass'): assert hasattr(cfg.domain_rand,'randomize_'+f); setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.domain_rand.push_robots=False
if a.orn is not None: [setattr(cfg.goal_ee.ranges,'delta_orn_'+k,[-a.orn,a.orn]) for k in 'rpy']
cfg.box.randomize_base_mass=False
cfg.asset.measure_dof_forces=True
env=make_env(cfg,a.seeds[0],'cpu'); assert not cfg.domain_rand.push_robots; env.leg_friction[:]=a.fric; env.action_delay=a.delay; ARMK=[torch.as_tensor(getattr(cfg.control,'arm_drive_'+k),dtype=torch.float)*torch.ones(6) for k in ('stiffness','damping')]
np_=cfg.env.num_proprio
lim=env.torque_limits; print('num_proprio',np_,'dofs',env.dof_names,'limits',lim)
apr=env.gym.get_actor_dof_properties(env.envs[0],env.actor_handles[0]); eff=torch.tensor(np.array(apr['effort'][12:18])); lo=np.array(apr['lower'][12:18]); hi=np.array(apr['upper'][12:18])
mass=sum(b.mass for b in env.gym.get_actor_rigid_body_properties(env.envs[0],env.actor_handles[0])); print('mass',mass,'arm effort',eff.numpy())
if fixed:
    command=torch.tensor([[COM[c][0],0.,COM[c][1]] for c,_ in cases]).repeat_interleave(a.repeat,0); goal=torch.tensor([G[g][1:] for _,g in cases],dtype=torch.float).repeat_interleave(a.repeat,0)
    env._resample_commands=lambda ids: env.commands.__setitem__(ids,command[ids])
else:
    walk=torch.arange(n)>=n//3; orig=env._resample_commands
    def rs(ids):
        orig(ids); env.commands[ids]*=walk[ids][:,None]
        if a.forward: env.commands[ids,0]=env.commands[ids,0].abs()
    env._resample_commands=rs
gh=env._termination_ground_height if hasattr(env,'_termination_ground_height') else (lambda: torch.zeros(n))
warm,ramp,steps=1.,3.,int(a.seconds/env.dt); print('dt',env.dt)
for ck in a.ckpt:
    d=D0; ex=d['model_state_dict'].get('critic.state_weight'); TR.policy.num_critic_state=0 if ex is None else ex.size(0); model=build_model(TR,'cpu'); model.load_state_dict(d['model_state_dict'],strict=True); model.eval()
    for seed in a.seeds:
        t0=time.time(); set_seed(seed); env.global_steps=10**9; env.reset()
        if not fixed: env._resample_ee_goal(torch.arange(n),is_init=True)
        env.global_steps=10**9
        start=env.init_end_ee_sphere.expand(n,3); fell=torch.zeros(n,dtype=torch.bool); log=[]
        with torch.no_grad():
            for i in range(steps):
                if fixed:
                    t=min(max((i*env.dt-warm)/ramp,0.),1.); env.commands[:]=command; env.curr_ee_goal_sphere[:]=start+t*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
                env.step(model.act_inference(env.get_observations(),hist_encoding=True).clone())
                fell|=env.reset_buf.bool()&~env.time_out_buf.bool()
                if i*env.dt>=warm+ramp+1.:
                    tau=(ARMK[0]*(env.arm_position_targets-env.dof_pos[:,12:18])-ARMK[1]*env.dof_vel[:,12:18])/eff; legs=(env.torques[:,:12].abs()/env.torque_limits[:12])
                    f=env.contact_forces[:,env.feet_indices].norm(dim=-1); roll,pitch,_=euler_from_quat(env.base_quat); q=env.ee_orn/env.ee_orn.norm(dim=-1,keepdim=True)
                    ang=2*torch.acos((q*env.ee_goal_orn_quat).sum(-1).abs().clamp(max=1.)); e=quat_rotate_inverse(env.base_yaw_quat,env.ee_pos-env.curr_ee_goal_cart_world)
                    held=(env.goal_timer>=env.traj_timesteps).float() if not fixed else torch.ones(n)
                    log.append(torch.cat([env.base_lin_vel[:,:1],env.base_ang_vel[:,2:3],env.commands[:,:1],env.commands[:,2:3],e,ang[:,None],(env.root_states[:,2]-gh())[:,None],roll[:,None],pitch[:,None],f,
                        held[:,None],env.curr_ee_goal_cart_world[:,2:3]-gh()[:,None],env.curr_ee_goal_sphere[:,:1],env.dof_pos[:,12:18],tau,env.reset_buf[:,None].float(),env.base_lin_vel[:,1:2],(legs>.97).float(),env.dof_pos[:,:12]],1).numpy().astype(np.float32).copy())
        x=np.stack(log); name='%s_%s_d%d_f%g_s%d'%(os.path.basename(ck)[:-3]+a.tag,a.mode,a.delay,a.fric,seed)
        np.savez(os.path.join(a.out,name+'.npz'),x=x,fell=fell.numpy(),case=np.repeat([c for c,_ in cases],a.repeat) if fixed else np.where(walk.numpy(),'walk','stand'),goal=np.repeat([g for _,g in cases],a.repeat) if fixed else np.zeros(n),lo=lo,hi=hi,mass=mass,iter=d['iter'])
        ok=~fell.numpy(); v=x[:,ok]; st=v[:,(np.repeat([c for c,_ in cases],a.repeat) if fixed else np.where(walk.numpy(),'walk','stand'))[ok]=='stand']
        print('RUN %s fell %d/%d  %.0fs | stand ee %.1f mm orn %.1f deg h %.3f feetF/mg %.2f taumax %s'%(name,fell.sum(),n,time.time()-t0,1e3*np.linalg.norm(st[...,4:7],axis=-1).mean(),57.3*st[...,7].mean(),st[...,8].mean(),st[...,11:15].sum(-1).mean()/mass/9.81,np.abs(st[...,24:30]).max((0,1)).round(2)),flush=True)
