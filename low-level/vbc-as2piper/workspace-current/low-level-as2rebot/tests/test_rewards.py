"""Reward options: off = VBC values, on = allowance for floor goals only."""
from as2rebot.run import make_env
from as2rebot.configs import configs, options
import torch
cfg, _ = configs(options('B0', dict(num_envs=16)), 1); env = make_env(cfg, 1, 'cpu'); env.reset(); r = env.reward_container
env.commands[:] = 0; h = env._termination_ground_height()
env.root_states[:, 2] = h + .3044; env.dof_pos[:, :12] = env.default_dof_pos[..., :12]; env.dof_pos[:, 1] += 1.
env.curr_ee_goal_cart_world[:, 2] = h + torch.linspace(0, .6, 16)
base = r._reward_base_height()[0].clone(), r._reward_stand_still()[0].clone()
assert torch.allclose(base[0], torch.full((16,), .02), atol=1e-4) and torch.allclose(base[1], torch.full((16,), torch.exp(torch.tensor(-.05)).item()), atol=1e-4)
env.cfg.rewards.floor_posture_slack, env.cfg.rewards.floor_height_slack = 3., .04
new = r._reward_base_height()[0], r._reward_stand_still()[0]; floor = env.curr_ee_goal_cart_world[:, 2] - h < .15; air = env.curr_ee_goal_cart_world[:, 2] - h > .30
assert (new[0][floor] == 0).all() and (new[1][floor] == 1).all() and torch.equal(new[0][air], base[0][air]) and torch.equal(new[1][air], base[1][air])
env.root_states[:, 2] = h + .35; assert torch.allclose(r._reward_base_height()[0], torch.full((16,), .0256), atol=1e-3)
# Lifted-foot term: 50 mm clearance on one foot costs 0.05 when standing and nothing when walking.
env.rigid_body_state[:, env.feet_indices, 2] = r_ground = (env._reward_foot_ground_heights() + env.cfg.rewards.foot_radius)
env.rigid_body_state[:, env.feet_indices[3], 2] += .05
assert torch.allclose(r._reward_stand_feet_height()[0], torch.full((16,), .05), atol=1e-4)
assert torch.allclose(r._reward_stand_feet_lift()[0], torch.ones(16), atol=1e-4)          # one foot fully lifted counts 1
env.rigid_body_state[:, env.feet_indices[3], 2] -= .035; assert torch.allclose(r._reward_stand_feet_lift()[0], torch.full((16,), .5), atol=1e-3)
env.rigid_body_state[:, env.feet_indices[3], 2] -= .011; assert (r._reward_stand_feet_lift()[0] == 0).all()
env.rigid_body_state[:, env.feet_indices[3], 2] += .046
env.commands[:, 0] = .5; assert (r._reward_stand_feet_height()[0] == 0).all() and (r._reward_stand_feet_lift()[0] == 0).all()
# Lean term: free up to 15 deg, then linear; yaw and roll do not matter.
from isaacgym.torch_utils import quat_from_euler_xyz
p = torch.linspace(-.8, .8, 16); env.base_quat[:] = quat_from_euler_xyz(torch.full((16,), .1), p, torch.linspace(-3, 3, 16))
assert torch.allclose(r._reward_pitch_excess()[0], torch.clamp(p.abs() - .26, min=0.), atol=1e-4)
print('OUT reward options OK')
