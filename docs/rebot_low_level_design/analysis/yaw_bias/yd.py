"""Slow yaw bias: yaw command x forward speed x goal, nominal robot, the checkpoint's own options.
usage: yb.py out.npz ckpt '{"delay":1,"fric":0,"noise":0,"fix":0,"seed":5,"sec":12}'
fix=1: second pass in which the policy is told a corrected yaw command (cancels the bias of pass 1) while rewards keep the true command."""
import sys,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
import torch,numpy as np
out,ck=sys.argv[1:3]; S=dict(delay=1,fric=0.,noise=0,fix=0,seed=5,sec=12,rep=4,rand=0); S.update(json.loads(sys.argv[3]))
V=[(0.,0.)]+[(0.,y) for y in(.6,-.6,1.,-1.)]+[(.4,y) for y in(0.,.3,-.3,.6,-.6,1.,-1.)]+[(.8,y) for y in(0.,.6,-.6)]+[(-.4,0.)]
c=torch.load(ck,map_location='cpu'); opt={**options('B0'),**{k:v for k,v in c.get('options',{}).items() if v is not None}}; C=[(v,y,g) for v,y in V for g in range(8) for _ in range(S['rep'])]; N=len(C)
opt.update(num_envs=N,terrain='flat',leg_friction=1.); cfg,tr=configs(opt,S['seed'])
if not S['rand']:
    for k in('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+k,False)
cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000; cfg.env.teleop_mode=True
env=make_env(cfg,S['seed'],'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(c['model_state_dict']); m.eval(); env._resample_commands=lambda i:None
env.leg_friction[:]=S['fric']; cz=cfg.goal_ee.sphere_center.z_invariant_offset; fl=lambda r,y:(r,float(-np.arcsin((cz-.05)/r)),y)
G=[(.45,.5,0.),(.65,0.,0.),(.6,.3,.6),(.6,.3,-.6),fl(.52,0.),fl(.65,0.),fl(.6,.7),fl(.6,-.7)]
cmd=torch.tensor([[a,0.,b] for a,b,_ in C]); goal=torch.tensor([G[g] for _,_,g in C],dtype=torch.float); st=env.init_end_ee_sphere.expand(N,3); T=int(S['sec']/env.dt); W=250; R=dict(C=np.array(C),opt=json.dumps({k:opt[k] for k in('arm_ik','arm_drive','wrist_camera')}))
pp=cfg.env.num_proprio; nh=cfg.env.history_len; YI=pp-5-7; idx=[YI]+[env.obs_buf.shape[1]-nh*pp+h*pp+YI for h in range(nh)]; sc=float(env.commands_scale[2]); sums=env.episode_sums; walk=cmd.abs().sum(1)>0
gen=np.random.default_rng(3); SEQ=[cmd.clone()]+[torch.tensor([[V[k][0],0.,V[k][1]] for k in gen.integers(0,len(V)-1,N)]) for _ in range(12)]
def run(tag,delta):
    torch.manual_seed(S.get('rs',0)); np.random.seed(S.get('rs',0)); env.reset(); env.global_steps=10**9 if S['delay'] else 0; fell=torch.zeros(N,dtype=torch.bool); L=[]; CM=[]; rs={}; I=torch.zeros(N)
    with torch.no_grad():
        for i in range(T):
            cmd=SEQ[i//150]; walk=cmd.abs().sum(1)>0; CM.append(cmd[:,2].numpy().copy()) if i>=W else None; env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=st+min(max((i*env.dt-1)/3,0),1)*(goal-st); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal(); o=env.get_observations().clone()
            if i==20 and 0: assert torch.allclose(o[:,idx],(cmd[:,2]*sc)[:,None].expand(-1,len(idx)),atol=.06),'yaw command index'   # observation noise is included
            
            if S.get('ki') and i>=100: I=(I+S['ki']*env.dt*(cmd[:,2]-env.base_ang_vel[:,2]-S.get('gyro',0.)))*walk; I=I.clamp(-.3,.3)
            o[:,idx]+=((delta+I)*sc)[:,None]; a=m.act_inference(o,hist_encoding=True)
            if S['noise']: a=a+S['noise']*torch.randn_like(a)*m.std
            if i==W: rs={k:v.clone() for k,v in sums.items()}
            env.step(a); fell|=env.reset_buf.bool()
            if i>=W: r,p,_=euler_from_quat(env.base_quat); L.append(torch.stack([env.base_ang_vel[:,2],env.base_lin_vel[:,0],env.base_lin_vel[:,1],r,p,env.root_states[:,2],(env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1)],1).numpy().astype(np.float32).copy())
    X=np.stack(L); R[tag+'cmd']=np.stack(CM); R[tag+'X']=X; R[tag+'fell']=fell.numpy(); R[tag+'rew']=np.stack([((sums[k]-rs[k])/(T-W)).numpy() for k in rs],1); R['terms']=np.array(list(rs)); return X,fell.numpy()
X,fell=run('a',torch.zeros(N)); E=X[:,:,0]-R['acmd']; K=(E.shape[0]//150)*150; off=(150-W%150)%150; Y=E[off:off+((E.shape[0]-off)//150)*150].reshape(-1,150,N)[:,:,~fell]; M=R['acmd'][off:off+Y.shape[0]*150:150][:,~fell]; tn=M!=0
print('RESULT',ck.split('/')[-1],S,'fell',int(fell.sum()),'yaw rmse %.3f'%(E[:,~fell]**2).mean()**.5,'| heading error after 3 s [deg] turning %.2f straight/stop %.2f'%(57.3*np.sqrt(((Y.sum(1)*.02)[tn]**2).mean()),57.3*np.sqrt(((Y.sum(1)*.02)[~tn]**2).mean())),'| slow rms by 0.5 s after the change',np.round([np.sqrt((Y[:,j*25:(j+1)*25].mean(1)**2).mean()) for j in range(6)],3).tolist(),'| ee mm %.1f vx rmse -'%(1e3*X[:,~fell,6].mean()),flush=True); sys.exit()
e=X[:,:,0].mean(0)-cmd[:,2].numpy(); s=X[:,:,0].reshape(-1,25,N).mean(1)-cmd[:,2].numpy(); ok=~fell; w=walk.numpy(); air=goal[:,1].numpy()>-.2
print(ck.split('/')[-1],S,'fell',int(fell.sum()),'slow air %.3f floor %.3f'%tuple((s[:,ok&w&q]**2).mean()**.5 for q in(air,~air)),flush=True)
if S['fix']:
    key=np.array([hash((round(a,2),round(b,2),g)) for a,b,g in C]); em=np.array([e[(key==k)&ok].mean() if ((key==k)&ok).any() else 0. for k in key]); d=torch.tensor(-em,dtype=torch.float)*1.05*(S['fix']==1); d[~walk]=0
    X2,f2=run('b',d); s=X2[:,:,0].reshape(-1,25,N).mean(1)-cmd[:,2].numpy(); print('sigma',cfg.rewards.tracking_sigma,'scale',env.reward_scales['tracking_ang_vel'],'  corrected slow air %.3f floor %.3f'%tuple((s[:,~f2&w&q]**2).mean()**.5 for q in(air,~air)),'fell',int(f2.sum()),flush=True); R['delta']=d.numpy()
np.savez_compressed(out,**R)
