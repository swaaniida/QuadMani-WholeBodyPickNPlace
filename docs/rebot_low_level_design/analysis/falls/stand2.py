"""All robots stand (zero command) in HW2's training setup and get identical pushes every 2.5 s. usage: stand.py out.npz base_ckpt ckpt '{"noise":0,"delay":0,"hist":1,"vx":0}'"""
import sys,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
from isaacgym.torch_utils import quat_rotate_inverse
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
import torch,numpy as np
out,base,ck=sys.argv[1:4]; S=dict(noise=0,delay=0,hist=1,vx=0.,max=.991,N=512,K=5,seed=11,hip=0.); S.update(json.loads(sys.argv[4])); N,K=S['N'],S['K']
opt={**options('B0'),**{k:v for k,v in torch.load(base,map_location='cpu')['options'].items() if v is not None}}; opt.update(num_envs=N)
cfg,tr=configs(opt,S['seed']); cfg.terrain.num_rows=cfg.terrain.num_cols=8; cfg.terrain.border_size=10; cfg.domain_rand.push_robots=False
env=make_env(cfg,S['seed'],'cpu'); m=build_model(tr,'cpu'); sd={k:v for k,v in torch.load(ck,map_location='cpu')['model_state_dict'].items() if not k.startswith('critic')}; u=m.load_state_dict(sd,strict=False); assert not u.unexpected_keys and all(k.startswith('critic') for k in u.missing_keys); m.eval()
env._resample_commands=lambda i:None; g=torch.Generator().manual_seed(S['seed']); V=(2*torch.rand(K,N,2,generator=g)-1)*S['max']; torch.manual_seed(S['seed']); np.random.seed(S['seed']); env.reset(); env.global_steps=10**9 if S['delay'] else 0; env.episode_length_buf[:]=0; env.max_episode_length=10**9
def st():
    ro,pi,_=euler_from_quat(env.base_quat); fp=env.rigid_body_state[:,env.feet_indices,:3]-env.root_states[:,None,:3]; b=torch.stack([quat_rotate_inverse(env.base_yaw_quat,fp[:,k]) for k in range(4)],1); y=b[:,:,1].sort(1)[0]; x=b[:,:,0].sort(1)[0]
    return torch.stack([env.root_states[:,2]-env._termination_ground_height(),y[:,2:].mean(1)-y[:,:2].mean(1),x[:,2:].mean(1)-x[:,:2].mean(1),ro,pi,env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height(),b[:,:,1].mean(1),b[:,:,0].mean(1)],1)
HB=torch.zeros(1,18); HB[0,[0,6]]=-S['hip']; HB[0,[3,9]]=S['hip']; R=[]; cur=None
with torch.no_grad():
    for i in range(125*(K+1)):
        env.commands[:]=0; env.commands[:,0]=S['vx']
        if i%125==0 and i:
            if cur is not None: R.append(cur)
            p=i//125-1; dv=V[p]; body=quat_rotate_inverse(env.base_yaw_quat,torch.cat([dv,torch.zeros(N,1)],1)); cur=dict(pre=torch.stack(W).mean(0),dv=body[:,:2].clone(),fell=torch.zeros(N,dtype=torch.bool),steps=torch.zeros(N),was=env.contact_forces[:,env.feet_indices,2]>1,when=torch.full((N,),-1.))
            env.root_states[:,7:9]=dv
            if hasattr(env,'guard'): env.guard.write_state()
            from isaacgym import gymtorch; env.gym.set_actor_root_state_tensor(env.sim,gymtorch.unwrap_tensor(env._root_states))
        if i%125==100: W=[]
        if i%125>=100: W.append(st())
        mean=m.act_inference(env.get_observations(),hist_encoding=bool(S['hist'])); env.step(mean+HB+S['noise']*torch.randn_like(mean)*m.std)
        if cur is not None:
            f=env.reset_buf.bool()&~cur['fell']; cur['when'][f]=i%125; cur['fell']|=f; c=env.contact_forces[:,env.feet_indices,2]>1; cur['steps']+=(c&~cur['was']).sum(1)*(~cur['fell']); cur['was']=c
R.append(cur)
A=torch.stack([torch.cat([r['pre'],r['dv'],r['fell'][:,None].float(),r['steps'][:,None],r['when'][:,None]],1) for r in R]).numpy().astype(np.float32)  # K x N x 13
np.savez_compressed(out,A=A); f=A[:,:,10]>0; d=np.hypot(A[:,:,8],A[:,:,9]); print(ck.split('/')[-1],S,'pushes',f.size,'fell %.1f%%'%(100*f.mean()),'by dv <.4 .4-.7 .7-1 >1:',['%.1f'%(100*f[(d>=a)&(d<b)].mean()) for a,b in((0,.4),(.4,.7),(.7,1),(1,2))],'height %.3f width %.3f length %.3f'%tuple(A[:,:,:3].mean((0,1))),flush=True)
