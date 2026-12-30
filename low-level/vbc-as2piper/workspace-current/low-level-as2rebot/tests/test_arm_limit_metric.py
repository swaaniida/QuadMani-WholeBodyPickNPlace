"""Shoulder-limit log values are right and logging them changes nothing. Run: python3 -m tests.test_arm_limit_metric"""
from as2rebot.run import make_env
from as2rebot.configs import configs, options
import torch
n = 16; cfg, _ = configs(options('G', dict(num_envs=n)), 1); env = make_env(cfg, 1, 'cpu'); env.reset()
for _ in range(5): env.step(torch.zeros(n, 18))

# 1. Known states: 8 floor goals of which 6 have J2 on the limit, 8 air goals of which 2 have J4 on the limit.
lower, upper = env.dof_pos_limits[12:18].unbind(1); arm = ((lower + upper) / 2).repeat(n, 1)
arm[:6, 1] = lower[1] + .01; arm[6, 1] = lower[1] + .05; arm[8:10, 3] = upper[3] - .01
env.dof_pos[:, 12:18] = arm; env.curr_ee_goal_cart_world[:8, 2] = .10; env.curr_ee_goal_cart_world[8:, 2] = .50
env.root_states[:8, 2] = .28; env.root_states[8:, 2] = .32
half = torch.deg2rad(torch.tensor(10.)) / 2; env.base_quat[:] = torch.tensor([0., 0., 0., 1.]); env.base_quat[:8] = torch.stack([half * 0, torch.sin(half), half * 0, torch.cos(half)])

# 2. Sampling and summarising leave every environment tensor and the random state untouched.
env.meter.clear(); before = {k: v.clone() for k, v in vars(env).items() if torch.is_tensor(v)}; rng = torch.get_rng_state()
env.meter.sample(); values = env.meter.summary()
changed = [k for k, v in before.items() if not torch.equal(torch.nan_to_num(v.float()), torch.nan_to_num(getattr(env, k).float()))]
assert not changed and torch.equal(rng, torch.get_rng_state()), changed
expected = {'Arm/J2_limit_share_floor': .75, 'Arm/any_limit_share_floor': .75, 'Arm/J2_limit_share_air': 0., 'Arm/any_limit_share_air': .25,
            'Posture/height_floor_m': .28, 'Posture/height_air_m': .32, 'Posture/pitch_floor_deg': 10., 'Posture/pitch_air_deg': 0.}
for key, value in expected.items(): assert abs(values[key] - value) < 1e-3, (key, values[key], value)

# 3. No floor goal in the window: the value is missing, not zero. Clearing drops the old samples.
env.curr_ee_goal_cart_world[:, 2] = .50; env.meter.clear(); env.meter.sample(); values = env.meter.summary()
assert 'Arm/J2_limit_share_floor' not in values and 'Arm/J2_limit_share_air' in values
print('OUT arm limit metric OK')
