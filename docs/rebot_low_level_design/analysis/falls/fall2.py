"""Falls under training conditions with switches. usage: fall2.py out.npz ckpt seed envs steps '{"noise":1,"push":1,"delay":0,"hist":0,"flat":0}'
W: per push x robot: time, commanded vx, yaw, |push dv|, dv lateral, z goal, rough, height, lean, stance width, stance length before push (mean of last 25 steps), fell within 100 steps"""
import sys,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
from isaacgym.torch_utils import quat_rotate_inverse
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
import torch,numpy as np
out,ck,seed,N,T=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:6]); S=dict(noise=1,push=1,delay=0,hist=0,flat=0,scale=1.); S.update(json.loads(sys.argv[6]))
c=torch.load(ck,map_location='cpu'); opt={**options('B0'),**{k:v for k,v in c['options'].items() if v is not None}}; opt.update(num_envs=N); it=int(c.get('iter',0))
if S['flat']: opt['terrain']='flat'
cfg,tr=configs(opt,seed)
if not S['flat']: cfg.terrain.num_rows=cfg.terrain.num_cols=8; cfg.terrain.border_size=10
if not S['push']: cfg.domain_rand.push_robots=False
env=make_env(cfg,seed,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(c['model_state_dict']); m.eval(); torch.manual_seed(seed); np.random.seed(seed)
print('delay_from',opt.get('delay_from'),'thresholds',cfg.termination.r_threshold,cfg.termination.p_threshold,cfg.termination.z_threshold,cfg.termination.height_reference,'terminate',cfg.asset.terminate_after_contacts_on)
env.reset(); env.global_steps=10**9 if S['delay'] else it*24; env.episode_length_buf[:]=torch.randint(0,int(env.max_episode_length),(N,))
if S['flat']: rough=torch.zeros(N)
else:
    t=env.terrain; H=t.height_field_raw; bo=int(cfg.terrain.border_size/cfg.terrain.horizontal_scale); L,Wd=t.length_per_env_pixels,t.width_per_env_pixels
    R=torch.tensor([[float(np.ptp(H[bo+i*L+8:bo+(i+1)*L-8,bo+j*Wd+8:bo+(j+1)*Wd-8]))*cfg.terrain.vertical_scale for j in range(8)] for i in range(8)])
X=[]; F=[]; PU=[]; last=torch.full((N,),10**6); O=env.get_observations(); pushed=[]
op=env._push_robots
def pr():
    a=env.root_states[:,7:9].clone(); op(); pushed.append((env.root_states[:,7:9]-a).clone())
env._push_robots=pr
with torch.no_grad():
    for i in range(T):
        # before the step: state 11 = goal z, goal d, vx, yaw, rough, height, roll, pitch, stance width, stance length, episode age
        q=env.base_quat; ro,pi,_=euler_from_quat(q); fp=env.rigid_body_state[:,env.feet_indices,:3]-env.root_states[:,None,:3]
        fb=torch.stack([quat_rotate_inverse(env.base_yaw_quat,fp[:,k]) for k in range(4)],1)
        rg=rough if S['flat'] else R[env.terrain_levels.long(),env.terrain_types.long()]
        x=torch.stack([env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height(),(env.curr_ee_goal_cart_world[:,:2]-env.root_states[:,:2]).norm(dim=1),env.commands[:,0],env.commands[:,2],rg,env.root_states[:,2]-env._termination_ground_height(),ro,pi,
            (fb[:,:,1].topk(2,1)[0].mean(1)-(-fb[:,:,1]).topk(2,1)[0].mul(-1).mean(1)),(fb[:,:,0].topk(2,1)[0].mean(1)-(-fb[:,:,0]).topk(2,1)[0].mul(-1).mean(1)),env.episode_length_buf.float()],1)
        X.append(x.numpy().astype(np.float32).copy()); last+=1; pushed.clear()
        mean=m.act_inference(O,hist_encoding=bool(S['hist'])); a=mean+S['noise']*S['scale']*torch.randn_like(mean)*m.std
        O=env.step(a)[0]; r=env.termination_reasons
        if pushed: PU.append((i,pushed[0].numpy().copy())); last[:]=0
        f=env.reset_buf.bool()&~r['timeout'].bool(); qm=env.termination_metrics
        for k in f.nonzero().flatten().tolist(): F.append([i,k,float(last[k])]+[float(r[n][k]) for n in('contact','roll','pitch','height')]+[float(qm['roll_rad'][k]),float(qm['pitch_rad'][k]),float(qm['height_above_ground_m'][k])])
X=np.stack(X); F=np.array(F,np.float32).reshape(-1,10)
np.savez_compressed(out,X=X.astype(np.float16),F=F,Pt=np.array([p[0] for p in PU]),Pv=np.array([p[1] for p in PU])); print(ck.split('/')[-1],S,'falls',len(F),'per 1000 %.4f'%(1000*len(F)/(N*T)),'after push<100:',int((F[:,2]<100).sum()),flush=True)
