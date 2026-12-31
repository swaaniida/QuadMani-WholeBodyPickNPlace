"""Arm-limit reward: zero with room, linear past the margin, capped, and off by default."""
from as2rebot.run import make_env
from as2rebot.configs import configs, options, preset_differences
import torch
assert all('/rewards/scales/arm_limit' not in [d[0] for d in preset_differences(p)] for p in ('A1', 'C', 'G'))
cfg, _ = configs(options('G', dict(num_envs=16, arm_limit=-2.)), 1); env = make_env(cfg, 1, 'cpu'); env.reset(); r = env.reward_container
assert env.reward_scales['arm_limit'] < 0
lower, upper = env.dof_pos_limits[12:18].unbind(1); middle = ((lower + upper) / 2).repeat(16, 1)
env.arm_request = middle.clone(); assert (r._reward_arm_limit()[0] == 0).all()
for joint in range(6):
    for side, limit in ((-1., lower), (1., upper)):
        past = torch.linspace(-.2, .6, 16); env.arm_request = middle.clone(); env.arm_request[:, joint] = limit[joint] + side * past
        assert torch.allclose(r._reward_arm_limit()[0], torch.clamp(past + .1, 0., .5), atol=1e-5), (joint, side)
env.step(torch.zeros(16, 18)); assert env.arm_request.shape == (16, 6) and torch.isfinite(env.arm_request).all()
print('OUT arm limit reward OK')
