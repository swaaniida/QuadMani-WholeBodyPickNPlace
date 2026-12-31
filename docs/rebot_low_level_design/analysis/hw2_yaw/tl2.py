"""Replay of training conditions: randomization, noise, pushes, random commands and goals, sampled actions.
usage: tl.py out.npz base_checkpoint 'json overrides' steps name=ckpt ..."""
import sys,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
import torch,numpy as np
out,base,mods,steps=sys.argv[1],sys.argv[2],json.loads(sys.argv[3]),int(sys.argv[4])
opt={**options('B0'),**{k:v for k,v in torch.load(base,map_location='cpu')['options'].items() if v is not None}}; opt.update(num_envs=512); det=mods.pop('det',0); opt.update(mods); print({k:opt[k] for k in('terrain','arm_ik','arm_drive','wrist_camera','leg_friction')})
cfg,tr=configs(opt,21)
if opt['terrain']=='mixed': cfg.terrain.num_rows=cfg.terrain.num_cols=6; cfg.terrain.border_size=10
env=make_env(cfg,21,'cpu'); m=build_model(tr,'cpu'); R={}; D=[]
step=env._compute_torques
def torq(a): t=step(a); D.append((t[:,:12].abs()>.97*env.torque_limits[:12]).float().mean(1)); return t
env._compute_torques=torq
for item in sys.argv[5:]:
    name,ck=item.split('='); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval(); torch.manual_seed(3); np.random.seed(3); env.reset(); env.global_steps=62425; env.episode_length_buf[:]=torch.randint(0,int(env.max_episode_length),(env.num_envs,)); env.meter.clear(); D.clear(); sat=[]
    with torch.no_grad():
        obs=env.get_observations()
        for i in range(steps): obs=env.step(m.act_inference(obs,hist_encoding=False) if det else m.act(obs,False))[0]; sat.append(torch.stack(D).mean(0)); D.clear()
    x=torch.stack(env.meter.physics)[150:].numpy(); p=torch.stack(env.meter.posture)[150:].numpy(); R[name]=np.concatenate([x[:,:,[0,2,3,5,6,7,8]],p[:,:,[0,3,4]],torch.stack(sat)[150:].numpy()[:,:,None]],2).astype(np.float32)
    print(name,'yaw rmse %.3f'%np.sqrt((x[:,:,2]**2).mean()),'vx rmse %.3f'%np.sqrt((x[:,:,0]**2).mean()),'fail/1k %.3f'%(1e3*(x[:,:,7]*(1-x[:,:,8])).mean()),flush=True)
R['fric']=np.zeros((512,12),np.float32) if env.leg_friction is None else env.leg_friction.numpy()
np.savez_compressed(out,**R)
