"""Standing robots with random goals, no noise: foot contact, EE error and posture by goal height."""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
from as2rebot.configs import configs,options
N=320; walk=float(sys.argv[2]); cfg,tr=configs(options('C',dict(num_envs=N)),7); cfg.domain_rand.push_robots=False
env=make_env(cfg,7,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(torch.load(sys.argv[1],map_location='cpu')['model_state_dict']); m.eval()
env.global_steps=10**9; env._resample_commands=lambda ids: None; torch.manual_seed(7); np.random.seed(7); env.reset(); L=[]; fall=0
with torch.no_grad():
    for i in range(360):
        env.commands[:]=0; env.commands[:,0]=walk; env.step(m.act_inference(env.get_observations(),hist_encoding=True))
        if i>60:
            fall+=int((env.reset_buf.bool()&~env.time_out_buf.bool()).sum()); g=env._termination_ground_height()
            L.append(torch.cat([(env.contact_forces[:,env.feet_indices].norm(dim=-1)>2).float(),(env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1,keepdim=True)*1e3,(env.curr_ee_goal_cart_world[:,2]-g)[:,None],(env.root_states[:,2]-g)[:,None],euler_from_quat(env.base_quat)[1][:,None]*57.3,env.base_lin_vel[:,:1]],1).clone())
x=torch.stack(L).numpy().reshape(-1,9); f=x[:,5]<.2
row=lambda k:' '.join('%.3g'%v for v in [*(100*x[k,:4].mean(0)),x[k,4].mean(),np.quantile(x[k,4],.95),x[k,6].mean(),x[k,7].mean(),x[k,8].mean()])
print('STAND',sys.argv[3],walk,'falls',fall,'| floor',row(f),'| air',row(~f),flush=True)
