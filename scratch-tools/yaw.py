"""Does the policy react to the yaw command at all? usage: yaw.py ckpt preset name"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
ck,pre,name=sys.argv[1:4]; C=[(v,w) for v in (0.,.4) for w in (-.6,0.,.6)]; rep=16; N=len(C)*rep
cfg,tr=configs(options(pre,dict(num_envs=N)),7); cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000
env=make_env(cfg,7,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval()
cmd=torch.tensor([[v,0.,w] for v,w in C]).repeat_interleave(rep,0); env._resample_commands=lambda i: None; torch.manual_seed(7); np.random.seed(7); env.reset(); env.global_steps=0; Y=[]; F=torch.zeros(N)
with torch.no_grad():
    for i in range(300):
        env.commands[:]=cmd; env.step(m.act_inference(env.get_observations(),hist_encoding=True)); F+=(env.reset_buf.bool()&~env.time_out_buf.bool()).float()
        if i>100: Y.append(env.base_ang_vel[:,2].clone())
y=torch.stack(Y).mean(0).view(len(C),rep); 
print('YAW %-8s stand %s slope %.2f | walk %s slope %.2f | sd %.2f falls %d'%(name,y[:3].mean(1).numpy().round(2),(y[2]-y[0]).mean()/1.2,y[3:].mean(1).numpy().round(2),(y[5]-y[3]).mean()/1.2,y.std(1).mean(),F.sum()))
