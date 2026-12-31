import sys; from as2rebot.run import make_env; from as2rebot.configs import configs,options; import torch, legged_gym.envs.rewards.maniploco_rewards as M
print(M.__file__)
R=[]
for far in (0.,14.):
    env=make_env(configs(options('V',dict(num_envs=64,pitch_ref=10.,pitch=-3.,pitch_ref_far=far)))[0],1,'cpu'); torch.manual_seed(0); env.reset()
    for i in range(30): env.step(torch.zeros(64,env.num_actions))
    g=env.curr_ee_goal_sphere; d=g[:,0]*torch.cos(g[:,1]); r=env.reward_container._reward_pitch_excess()[0]; print('far',env.cfg.rewards.pitch_ref_far,'dist',d.min().item(),d.max().item(),'share',env.reward_container._low_goal_share().mean().item(),'cost',r.mean().item())
    break_=far
    if far==0: 
        env.cfg.rewards.pitch_ref_far=.244; print('same env, far on:',env.reward_container._reward_pitch_excess()[0].mean().item()); break
