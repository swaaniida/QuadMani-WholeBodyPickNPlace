"""Yaw drift and sideways slip of trained policies, split into a part that keeps its direction when goal and command are mirrored (policy bias)
and a part that flips with them. usage: python3 -m tools.yaw_drift raw|inv|sym auto|vbc|geometry|integral|full checkpoint ...   (auto = arm mode of the training run)
raw = policy as it is, inv = mirrored observation and mirrored action (a policy bias changes sign), sym = average of both."""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot import mirror
from as2rebot.configs import configs,options
from as2rebot.evaluate import choose_arm_ik,training_setup
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
mode,ik=sys.argv[1:3]
trained={ck:choose_arm_ik(None,*training_setup(ck,torch.load(ck,map_location='cpu'))[::2])[0] for ck in sys.argv[3:]}
if ik=='auto': assert len(set(trained.values()))==1,'Different arm modes, run them separately: %s'%trained; ik=trained[sys.argv[3]]
from legged_gym.envs.manip_loco.as2_rebot_config import CENTER_Z as cz
fl=lambda r,y,z=.05:(r,float(-np.arcsin((cz-z)/r)),y)
C=[(0.,0.),(.4,0.),(.8,0.),(-.4,0.),(0.,.6),(0.,-.6),(.4,.6),(.4,-.6)]; G=[(.45,.5,0.),(.65,0.,0.),(.6,.3,.6),(.6,.3,-.6),fl(.52,0.),fl(.65,0.),fl(.6,.7),fl(.6,-.7)]
cases=[(c,g) for c in C for g in G]; rep=3; N=len(cases)*rep
cfg,tr=configs(options('B0',dict(num_envs=N,arm_ik=ik)),11); cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
env=make_env(cfg,11,'cpu'); m=build_model(tr,'cpu'); m.eval(); env._resample_commands=lambda i:None
cmd=torch.tensor([[c[0],0.,c[1]] for c,_ in cases]).repeat_interleave(rep,0); goal=torch.tensor([g for _,g in cases],dtype=torch.float).repeat_interleave(rep,0); st=env.init_end_ee_sphere.expand(N,3)
def act(o):
    a=m.act_inference(o,hist_encoding=True)
    if mode=='raw': return a
    b=torch.cat([mirror.legs(m.act_inference(mirror.observation(o),hist_encoding=True)[:,:12]),a[:,12:]],1)
    return b if mode=='inv' else .5*(a+b)
for ck in sys.argv[3:]:
    m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict'])
    torch.manual_seed(11); np.random.seed(11); env.reset(); env.global_steps=10**9; fell=torch.zeros(N,dtype=torch.bool); L=[]
    with torch.no_grad():
        for i in range(500):
            env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=st+min(max((i*env.dt-1)/3,0),1)*(goal-st); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
            env.step(act(env.get_observations())); fell|=env.reset_buf.bool()
            if i>=250:
                r,p,_=euler_from_quat(env.base_quat); f=env.contact_forces[:,env.feet_indices].norm(dim=-1)
                L.append(torch.cat([env.base_ang_vel[:,2:3],env.base_lin_vel[:,:2],(env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1)[:,None]*1e3,env.root_states[:,2:3],57.3*r[:,None],57.3*p[:,None],f,env.dof_pos[:,[0,3,6,9]]],1).numpy().astype(np.float32).copy())
    x=np.stack(L).astype(float); x[:,fell.numpy()]=np.nan; T=len(x); M=np.nanmean(x,0).reshape(8,8,rep,-1).mean(2); e=M[:,:,0]-np.array(C)[:,1:2]; same=(e+e[[0,1,2,3,5,4,7,6]][:,[0,1,3,2,4,5,7,6]])/2
    print('\n%s (%s, arm_ik %s, trained with '%(ck,mode,ik)+trained[ck]+'), falls %.1f%%'%(100*fell.float().mean())); print('%-18s | %-44s | %s'%('command','floor: same dir, flips, vx, EE mm, height','air: the same'))
    for k,name in((1,'forward 0.4'),(2,'forward 0.8'),(3,'backward 0.4'),(4,'turn 0.6'),(6,'0.4 + turn 0.6')): print('%-18s | '%name+' | '.join('%+.3f %.3f %+.2f %5.1f %.3f                 '%(same[k,s].mean(),np.abs(e-same)[k,s].mean(),M[k,s,1].mean(),M[k,s,3].mean(),M[k,s,4].mean()) for s in(slice(4,8),slice(0,4))))
    S=(M[:,:,2]+M[[0,1,2,3,5,4,7,6]][:,[0,1,3,2,4,5,7,6]][:,:,2])/2; V=np.nanmean(x[:,:,2]**2,0).reshape(8,8,rep).mean(2)
    print('  sideways speed m/s (same dir, RMS): '+' | '.join('%s floor %+.3f %.3f air %+.3f %.3f'%(name,S[k,4:].mean(),V[k,4:].mean()**.5,S[k,:4].mean(),V[k,:4].mean()**.5) for k,name in((1,'fwd 0.4'),(2,'fwd 0.8'),(3,'back 0.4'),(4,'turn L'),(6,'0.4+turn L'))))
    move=cmd.abs().sum(1).numpy()>0; floor=goal[:,1].numpy()<0; err=x[:,:,0]-cmd[:,2].numpy(); half=err.reshape(T//25,25,-1).mean(1)
    for name,s in(('air',~floor),('floor',floor)): print('  %-5s moving: yaw RMSE %.3f, 0.5 s mean RMSE %.3f | standing: least foot contact %.0f%%, lean %.1f deg'%(name,np.sqrt(np.nanmean(err[:,move&s]**2)),np.sqrt(np.nanmean(half[:,move&s]**2)),100*np.nanmin(np.nanmean(x[:,:,7:11][:,~move&s]>2,axis=(0,1))),np.nanmean(x[:,:,6][:,~move&s])))
