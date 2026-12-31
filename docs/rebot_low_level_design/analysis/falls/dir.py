"""Standing robots, pushes of exact size x body direction. usage: dir.py out.npz base ckpt '{"delay":0,"hip":0}'
A columns: size, direction(0 front 1 back 2 left 3 right), height, width, goal y, goal z, goal x, rough-free pitch, fell, when, first lift step, placed steps <=25, <=50, all, max slip, width change at 25, roll@15, roll@30"""
import sys,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
from isaacgym.torch_utils import quat_rotate_inverse,quat_apply
from isaacgym import gymtorch
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
import torch,numpy as np
out,base,ck=sys.argv[1:4]; S=dict(delay=0,N=512,K=4,seed=11,hip=0.); S.update(json.loads(sys.argv[4])); N,K=S['N'],S['K']; T=150
opt={**options('B0'),**{k:v for k,v in torch.load(base,map_location='cpu')['options'].items() if v is not None}}; opt.update(num_envs=N)
cfg,tr=configs(opt,S['seed']); cfg.terrain.num_rows=cfg.terrain.num_cols=8; cfg.terrain.border_size=10; cfg.domain_rand.push_robots=False
env=make_env(cfg,S['seed'],'cpu'); m=build_model(tr,'cpu'); u=m.load_state_dict({k:v for k,v in torch.load(ck,map_location='cpu')['model_state_dict'].items() if not k.startswith('critic')},strict=False); assert not u.unexpected_keys and all(k.startswith('critic') for k in u.missing_keys); m.eval()
env._resample_commands=lambda i:None; g=torch.Generator().manual_seed(7); SZ=torch.tensor([.4,.6,.8,1.]); DV=torch.tensor([[1.,0,0],[-1,0,0],[0,1,0],[0,-1,0]]); cell=torch.stack([torch.randperm(N,generator=g)%16 for _ in range(K)])
torch.manual_seed(S['seed']); np.random.seed(S['seed']); env.reset(); env.global_steps=10**9 if S['delay'] else 0; env.episode_length_buf[:]=0; env.max_episode_length=10**9; HB=torch.zeros(1,18); HB[0,[0,6]]=-S['hip']; HB[0,[3,9]]=S['hip']
def body(v): return quat_rotate_inverse(env.base_yaw_quat,v)
def feet(): return env.rigid_body_state[:,env.feet_indices,:3]
def width(): b=torch.stack([body(feet()[:,k]-env.root_states[:,:3]) for k in range(4)],1)[:,:,1].sort(1)[0]; return b[:,2:].mean(1)-b[:,:2].mean(1)
R=[]
with torch.no_grad():
    for i in range(T*(K+1)):
        env.commands[:]=0; j=i%T
        if j==0 and i:
            c=cell[i//T-1]; gb=body(env.curr_ee_goal_cart_world-env.root_states[:,:3]); hh=env.root_states[:,2]-env._termination_ground_height(); w0=width(); f0=feet()[:,:,:2].clone(); anchor=f0.clone(); lastc=f0.clone()
            env.root_states[:,7:9]=quat_apply(env.base_yaw_quat,DV[c%4]*SZ[c//4][:,None])[:,:2]
            if hasattr(env,'guard'): env.guard.write_state()
            env.gym.set_actor_root_state_tensor(env.sim,gymtorch.unwrap_tensor(env._root_states))
            q=dict(size=SZ[c//4],dir=(c%4).float(),h=hh.clone(),w=w0,gy=gb[:,1],gz=env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height(),gx=gb[:,0],pitch=euler_from_quat(env.base_quat)[1].clone(),fell=torch.zeros(N),when=torch.full((N,),-1.),lift=torch.full((N,),-1.),s25=torch.zeros(N),s50=torch.zeros(N),sall=torch.zeros(N),slip=torch.zeros(N),dw=torch.zeros(N),r15=torch.zeros(N),r30=torch.zeros(N)); was=torch.ones(N,4,dtype=torch.bool); air=torch.zeros(N,4)
        mean=m.act_inference(env.get_observations(),hist_encoding=True); env.step(mean+HB)
        if i>=T:
            j1=j+1; f=env.reset_buf.bool()&(q['fell']==0); q['when'][f]=j1; q['fell'][f]=1; al=q['fell']==0
            con=env.contact_forces[:,env.feet_indices,2]>1; p=feet()[:,:,:2]; off=(~con).any(1)&(q['lift']<0)&al; q['lift'][off]=j1
            air=torch.where(con,air,air+1); land=con&~was; moved=(p-lastc).norm(dim=2)>.03; st=(land&moved&(air>=3)).sum(1)*al; anchor=torch.where(land[:,:,None],p,anchor); lastc=torch.where(con[:,:,None],p,lastc); air=torch.where(con,torch.zeros_like(air),air)
            q['sall']+=st; q['s50']+=st*(j1<=50); q['s25']+=st*(j1<=25)
            sl=((p-anchor).norm(dim=2)*(con&was)).max(1)[0]; q['slip']=torch.where(al,torch.maximum(q['slip'],sl),q['slip']); was=con.clone()
            ro=euler_from_quat(env.base_quat)[0]
            if j1==15: q['r15']=torch.where(al,ro,q['r15']).clone()
            if j1==25: q['dw']=torch.where(al,width()-q['w'],q['dw'])
            if j1==30: q['r30']=torch.where(al,ro,q['r30']).clone()
            if j1==T: R.append(torch.stack(list(q.values()),1).clone())
A=torch.stack(R).numpy().astype(np.float32); np.savez_compressed(out,A=A,cols=np.array(list(q))); a=A.reshape(-1,A.shape[-1]); print(ck.split('/')[-1],S,'fell %.1f%%'%(100*a[:,8].mean()),flush=True)
