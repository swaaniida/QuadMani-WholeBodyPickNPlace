"""Accepted EE goals must not depend on the body lean. Run: python3 -m tests.test_goal_box"""
from as2rebot.run import make_env
import torch
from isaacgym.torch_utils import quat_from_euler_xyz
from as2rebot.configs import configs, options

n = 512; cfg, _ = configs(options('B0', dict(num_envs=n)), 1); env = make_env(cfg, 1, 'cpu'); env.reset(); ids = torch.arange(n); zero = torch.zeros(n)

def draw(frame, pitch_deg):
    cfg.goal_ee.leg_box_frame = frame; torch.manual_seed(0); env.ee_goal_sphere[:] = env.init_end_ee_sphere; goals = []
    env.root_states[:, 3:7] = quat_from_euler_xyz(zero, zero + pitch_deg / 57.2958, zero); env.root_states[:, 2] = .30
    env.base_yaw_quat[:] = quat_from_euler_xyz(zero, zero, zero)
    for i in range(20):
        env._resample_ee_goal(ids)
        if i >= 4: goals.append(env.ee_goal_cart.clone())
    g = torch.cat(goals); low = g[:, 2] + cfg.goal_ee.sphere_center.z_invariant_offset < .15
    near = low & (g[:, 0] < .25) & (g[:, 1].abs() < .25)
    return float(low.float().mean()), float(near.sum() / low.sum())

table = {(f, p): draw(f, p) for f in ('body', 'yaw') for p in (0, 20, 40)}
for (f, p), (low, near) in table.items(): print('%-4s pitch %2d: floor goals %.1f%%, of these next to the feet %.1f%%' % (f, p, 100 * low, 100 * near))
assert table['body', 0][1] == 0 and table['body', 40][1] > .2, 'body frame: expected the known dependence on lean'
assert all(table['yaw', p][1] == 0 for p in (0, 20, 40)) and abs(table['yaw', 40][0] - table['yaw', 0][0]) < .01, 'yaw frame: goals depend on lean'
print('GOAL BOX OK')
