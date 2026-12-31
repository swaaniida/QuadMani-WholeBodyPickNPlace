"""How often training draws goals near (25 cm, 35 cm), and time share of the moving goal there."""
from as2rebot.run import make_env; from as2rebot.configs import configs,options; import torch,numpy as np
h=torch.load('ck/HW2_2600.pt',map_location='cpu')['options']; opt={**options('V'),**{k:v for k,v in h.items() if k in options('V')},'num_envs':1500,'terrain':'flat'}
cfg,_=configs(opt,1); env=make_env(cfg,1,'cpu'); env.reset(); ids=torch.arange(1500); CZ=cfg.goal_ee.sphere_center.z_invariant_offset; T=[]; E=[]; tt=float((env.traj_timesteps/env.traj_total_timesteps).float().mean())
for _ in range(40):
    env._resample_ee_goal(ids); a,b=env.ee_start_sphere.clone(),env.ee_goal_sphere.clone(); E.append(b)
    for u in np.linspace(0,1,11): T.append((torch.lerp(a,b,torch.tensor(float(min(u/tt,1.))))))
for l,x in (('drawn goals',torch.cat(E)),('time',torch.cat(T))):
    z=CZ+x[:,0]*torch.sin(x[:,1]); d=x[:,0]*torch.cos(x[:,1]); y=x[:,2].abs(); f=lambda m:100*m.float().mean().item(); print(l,'moving share %.2f'%tt,'z<.15 %.1f%%'%f(z<.15),'z .15-.35 %.1f%%'%f((z>=.15)&(z<.35)),'of these d<.40 %.1f%%, .40-.50 %.1f%%, >.50 %.1f%% (of all)'%tuple(f((z>=.15)&(z<.35)&(d>=lo)&(d<hi)) for lo,hi in ((0,.4),(.4,.5),(.5,9))),'also straight ahead |yaw|<.5: %.1f%%'%f((z>=.15)&(z<.35)&(d<.4)&(y<.5)),'z<.15 d<.40 %.1f%%'%f((z<.15)&(d<.4)))
