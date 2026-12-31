"""Preset V: new options are off elsewhere, the standing contact term matches the VBC amount, the floor terms are the VBC ones."""
from as2rebot.run import make_env
from as2rebot.configs import PRESETS, configs, options
import torch
from legged_gym.utils.helpers import class_to_dict
for name in PRESETS:
    scales = class_to_dict(configs(options(name))[0])['rewards']['scales']
    if name != 'V': assert configs(options(name))[0].rewards.pitch_free == .26
    if name != 'V': assert (scales['stand_no_contact'], scales['feet_contact_forces'], scales['feet_jerk']) == (0., -.001, -.0002), name
cfg, _ = configs(options('V', dict(num_envs=16)), 1); env = make_env(cfg, 1, 'cpu'); env.reset(); r = env.reward_container
assert not {'feet_contact_forces', 'feet_jerk', 'stand_feet_lift', 'stand_feet_height'} & set(env.reward_scales)
assert cfg.rewards.floor_posture_slack == cfg.rewards.floor_height_slack == cfg.goal_ee.floor_fraction == 0.
# Lean costs 1 per rad from the first degree, the arm-limit term pays 2 per rad of missing arm travel.
from isaacgym.torch_utils import quat_from_euler_xyz
lean = torch.linspace(-.7, .7, 16); keep = env.base_quat.clone(); env.base_quat[:] = quat_from_euler_xyz(torch.zeros(16), lean, torch.zeros(16))
assert torch.allclose(env.reward_scales['pitch_excess'] * r._reward_pitch_excess()[0], -lean.abs(), atol=1e-4); env.base_quat[:] = keep
assert env.reward_scales['arm_limit'] == -2.
# Standing: 0 to 4 feet off the ground cost 0, .25, .5, .75, 1; walking costs nothing.
env.commands[:] = 0.; lifted = torch.arange(16) % 5
env.contact_filt = torch.arange(4)[None] >= lifted[:, None]
cost = env.reward_scales['stand_no_contact'] * r._reward_stand_no_contact()[0]
assert torch.allclose(cost, -lifted.float() / 4)
# The difference equals the original VBC term (scale -2, minus sign inside) for the real standing gait clock.
env.contact_forces[:, env.feet_indices] = 0.; env.contact_forces[:, env.feet_indices, 2] = 60. * env.contact_filt
env._step_contact_targets(); assert torch.allclose(env.desired_contact_states, torch.full((16, 4), .5), atol=1e-4)
force = env.contact_forces[:, env.feet_indices].norm(dim=-1)
vbc = -2. * -((1 - env.desired_contact_states) * (1 - torch.exp(-force ** 2 / .5))).sum(1) / 4
assert torch.allclose(vbc - 1., cost, atol=1e-3)
assert (r._reward_tracking_contacts_shaped_force()[0] == 0).all()        # the current code pays nothing while standing
env.commands[:, 0] = .5; assert (r._reward_stand_no_contact()[0] == 0).all()
# The symmetric speed term is the unused VBC term tracking_lin_vel_x_l1 for every moving command.
env.commands[:, 0] = torch.linspace(.2, .8, 16); env.commands[1::2, 0] *= -1; env.base_lin_vel[:, 0] = torch.linspace(-1., 1.5, 16)
c = env.commands[:, 0].abs(); assert torch.allclose(r._reward_tracking_lin_vel_sym()[0] * c / (c + .01), r._reward_tracking_lin_vel_x_l1()[0], atol=1e-3)
for _ in range(5): out = env.step(torch.zeros(16, 18))
assert torch.isfinite(out[2]).all()
print('OUT design review preset OK')
