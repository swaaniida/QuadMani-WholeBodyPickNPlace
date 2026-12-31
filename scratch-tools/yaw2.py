"""Which test condition changes the turning result? usage: yaw2.py ckpt name rand(0/1) goal(random|0..7)"""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
from as2rebot.evaluate import goals
ck,name,rnd,gl=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; C=[(0.,-.6),(0.,0.),(0.,.6)]; rep=16; N=len(C)*rep
cfg,tr=configs(options('B0',dict(num_envs=N)),7); cfg.domain_rand.push_robots=False; cfg.env.episode_length_s=10000
if not rnd:
    for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
cfg.env.teleop_mode=gl!='random'
env=make_env(cfg,7,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval()
G=goals(cfg.goal_ee.sphere_center.z_invariant_offset); cmd=torch.tensor([[v,0.,w] for v,w in C]).repeat_interleave(rep,0); env._resample_commands=lambda i: None
torch.manual_seed(7); np.random.seed(7); env.reset(); env.global_steps=0; Y=[]; F=torch.zeros(N); st=env.init_end_ee_sphere.expand(N,3)
goal=None if gl=='random' else torch.tensor(G[int(gl)][1:],dtype=torch.float).expand(N,3)
with torch.no_grad():
    for i in range(400):
        env.commands[:]=cmd
        if goal is not None: env.curr_ee_goal_sphere[:]=st+min(max((i*env.dt-1)/3,0),1)*(goal-st); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
        env.step(m.act_inference(env.get_observations(),hist_encoding=True)); F+=(env.reset_buf.bool()&~env.time_out_buf.bool()).float()
        if i>200: Y.append(env.base_ang_vel[:,2].clone())
y=torch.stack(Y).mean(0).view(3,rep); fr=getattr(env,'friction_coeffs_tensor',None)
print('YAW2 %-8s rand %d goal %-22s yaw for -.6/0/.6: %s slope %.2f sd %.2f falls %d friction %s'%(name,rnd,gl if goal is None else str(tuple(round(q,2) for q in G[int(gl)][1:])),y.mean(1).numpy().round(2),(y[2]-y[0]).mean()/1.2,y.std(1).mean(),F.sum(),'%.2f-%.2f'%(fr.min(),fr.max()) if fr is not None else '?'))
