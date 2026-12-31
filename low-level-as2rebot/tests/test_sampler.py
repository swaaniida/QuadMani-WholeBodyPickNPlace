"""Goal distribution actually produced by the environment (after path rejection), standing robot."""
import sys
import numpy as np
from as2rebot.run import make_env
from as2rebot.configs import configs, options
import torch
floor = float(sys.argv[1]); n = 256
cfg, _ = configs(options('B0', dict(num_envs=n, floor=floor)), 1); cfg.env.episode_length_s = 10000
env = make_env(cfg, 1, 'cpu'); env.reset(); ids = torch.arange(n); Z, kept, X = [], [], []
env.base_yaw_quat[:] = torch.tensor([0., 0., 0., 1.]); env.root_states[:, 3:7] = torch.tensor([0., 0., 0., 1.]); env.root_states[:, 2] = .3244
for _ in range(60):
    before = env.ee_goal_sphere.clone(); env._resample_ee_goal(ids)
    s = env.ee_goal_sphere; Z.append((env.ee_goal_cart[:, 2] + env.ee_goal_center_offset[:, 2]).clone()); X.append((env.ee_goal_cart[:, 0] + env.ee_goal_center_offset[:, 0]).clone()); kept.append((s == before).all(1))
    lo, hi = cfg.goal_ee.ranges.pos_l, cfg.goal_ee.ranges.pos_p
    assert (s[:, 0] >= lo[0] - 1e-5).all() and (s[:, 0] <= lo[1] + 1e-5).all() and (s[:, 1] >= hi[0] - 1e-4).all()
Z = torch.stack(Z[5:]).numpy(); X = torch.stack(X[5:]).numpy()
print('OUT floor draw %.2f: z<0.15 share %.1f%%, z min %.3f, all ten draws rejected %.1f%%, z quantiles %s, floor x 5-95%% %s' % (floor, 100 * (Z < .15).mean(), Z.min(), 100 * torch.stack(kept[5:]).float().mean(), np.quantile(Z, [.05, .25, .5, .75, .95]).round(2), np.quantile(X[Z < .15], [.05, .95]).round(2)))
