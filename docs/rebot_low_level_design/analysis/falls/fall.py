"""When does a policy fall under its own training conditions? usage: fall.py out.npz ckpt seed envs steps det(0/1)"""
import sys
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
import torch,numpy as np
out,ck,seed,N,T,det=sys.argv[1],sys.argv[2],*map(int,sys.argv[3:7])
c=torch.load(ck,map_location='cpu'); opt={**options('B0'),**{k:v for k,v in c['options'].items() if v is not None}}; opt.update(num_envs=N); it=int(c.get('iter',0))
cfg,tr=configs(opt,seed); cfg.terrain.num_rows=cfg.terrain.num_cols=8; cfg.terrain.border_size=10
env=make_env(cfg,seed,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(c['model_state_dict']); m.eval(); torch.manual_seed(seed); np.random.seed(seed)
env.reset(); env.global_steps=it*24; env.episode_length_buf[:]=torch.randint(0,int(env.max_episode_length),(N,))
t=env.terrain; H=t.height_field_raw; bo=int(cfg.terrain.border_size/cfg.terrain.horizontal_scale); L,Wd=t.length_per_env_pixels,t.width_per_env_pixels
rough=torch.tensor([[float(np.ptp(H[bo+i*L+8:bo+(i+1)*L-8,bo+j*Wd+8:bo+(j+1)*Wd-8]))*cfg.terrain.vertical_scale for j in range(8)] for i in range(8)])
lin=[]; F=[]; E=np.zeros((T,N,6),np.float32); O=env.get_observations()
print('iter',it,'push every',env.push_interval,'max',cfg.domain_rand.max_push_vel_xy,'rough tiles',(rough>.005).float().mean().item(),flush=True)
with torch.no_grad():
    for i in range(T):
        z=env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height(); d=(env.curr_ee_goal_cart_world[:,:2]-env.root_states[:,:2]).norm(dim=1)
        pre=torch.stack([z,d,env.commands[:,0],env.commands[:,2],rough[env.terrain_levels.long(),env.terrain_types.long()],torch.full((N,),float(env.common_step_counter%env.push_interval))],1); age=env.episode_length_buf.clone()
        O=env.step(m.act_inference(O,hist_encoding=False) if det else m.act(O,False))[0]; E[i]=pre.numpy(); r=env.termination_reasons; f=(env.reset_buf.bool()&~r['timeout'].bool())
        for k in f.nonzero().flatten().tolist():
            q=env.termination_metrics; F.append(pre[k].tolist()+[float(age[k]),float(q['pitch_rad'][k]),float(q['roll_rad'][k]),float(q['height_above_ground_m'][k])]+[float(r[n][k]) for n in('contact','roll','pitch','height')]+[i,k])
np.savez_compressed(out,E=E[::10],F=np.array(F,np.float32).reshape(-1,16)); print(ck.split('/')[-1],'falls',len(F),'per 1000',1000*len(F)/(N*T),flush=True)
