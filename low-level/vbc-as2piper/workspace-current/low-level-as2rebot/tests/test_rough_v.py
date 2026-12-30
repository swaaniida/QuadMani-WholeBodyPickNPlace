"""arm_limit ramp and the rough heightfield option: off by default, ramp equal to the PPO mixing ratio, terrain as VBC."""
from as2rebot.run import make_env
from as2rebot.configs import PRESETS, configs, options
from rsl_rl.algorithms.ppo import PPO
import torch
assert all(configs(options(p))[0].rewards.arm_limit_ramp_steps == 0 for p in PRESETS)
cfg, train = configs(options('V', dict(num_envs=16, arm_ramp=3000)), 1); env = make_env(cfg, 1, 'cpu'); env.reset(); r = env.reward_container
env.arm_request = env.dof_pos_limits[12:18, 1].repeat(16, 1) + .2; steps = train.runner.num_steps_per_env
class Fake: mixing_schedule = train.algorithm.mixing_schedule
for it in (0, 1, 300, 1500, 2999, 3000, 9000):
    env.global_steps = it * steps; Fake.counter = it; want = .3 * PPO.get_value_mixing_ratio(Fake)
    assert torch.allclose(r._reward_arm_limit()[0], torch.full((16,), want), atol=1e-6), it
cfg.rewards.arm_limit_ramp_steps = 0; env.global_steps = 0; assert torch.allclose(r._reward_arm_limit()[0], torch.full((16,), .3))
t, v = configs(options('V', dict(terrain='rough')))[0].terrain, configs(options('V', dict(terrain='vbc')))[0].terrain
assert (t.mesh_type, v.mesh_type) == ('heightfield', 'trimesh') and t.height == v.height == [0., .1] and t.flat_fraction == 0.
print('OUT rough V options OK')
