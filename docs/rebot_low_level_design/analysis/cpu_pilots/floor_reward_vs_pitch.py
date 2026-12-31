"""Physics test without a policy: a fixed, lowered and pitched base tracks near-floor goals with the training IK.
Usage: PYTHONPATH as in run.sh; python -m tests.test_floor_goals HEIGHT PITCH_DEG PAYLOAD"""
import sys
import numpy as np
from as2rebot.run import make_env
from as2rebot.configs import configs, options
import torch
from isaacgym import gymtorch
from legged_gym.envs.manip_loco.manip_loco import orientation_error

height, pitch, payload = map(float, sys.argv[1:4]); n = 64
cfg, _ = configs(options('B0', dict(num_envs=n, floor=1.)), 1)
cfg.asset.fix_base_link = True; cfg.init_state.pos = [0., 0., height]; cfg.init_state.rot = [0., float(np.sin(np.radians(pitch) / 2)), 0., float(np.cos(np.radians(pitch) / 2))]
cfg.init_state.origin_perturb_range = 0.; cfg.init_state.rand_yaw_range = 0.; cfg.env.episode_length_s = 10000
for flag in ('friction', 'base_mass', 'base_com', 'motor'): setattr(cfg.domain_rand, 'randomize_' + flag, False)
cfg.domain_rand.push_robots = False; cfg.domain_rand.gripper_added_mass_range = [payload, payload]; cfg.init_state.init_vel_perturb_range = 0.
env = make_env(cfg, 1, 'cpu')
# Fold the legs clear of the ground: this test is about the arm only.
env.default_dof_pos[:12] = torch.tensor([0., 1.4, -2.6] * 4)
root = env.base_init_state.clone()
def hold_root(ids):
    env.root_states[ids] = root; env.root_states[ids, :3] += env.env_origins[ids]
    env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states))
env._reset_root_states = hold_root; env.reset()
fingers = [i for i, b in enumerate(env.body_names) if 'finger' in b or b == 'rebot_end_link']
E, O, Z, hit = [], [], [], []; RW=[]; FL=[]
for i in range(1000):
    env.commands[:] = 0; env.reset_buf[:] = 0; env.step(torch.zeros(n, 18))
    if i < 250: continue
    RW.append(.8*env.reward_container._reward_tracking_ee_world()[0].clone()); FL.append(env.curr_ee_goal_cart_world[:,2]<.16)
    held = env.goal_timer > env.traj_timesteps + 15
    e = (env.curr_ee_goal_cart_world - env.ee_pos).norm(dim=-1); o = orientation_error(env.ee_goal_orn_quat, env.ee_orn / env.ee_orn.norm(dim=-1, keepdim=True)).norm(dim=-1)
    E.append(torch.where(held, e, torch.full_like(e, float('nan')))); O.append(torch.where(held, o, torch.full_like(o, float('nan')))); Z.append(env.curr_ee_goal_cart_world[:, 2].clone())
    hit.append(env.contact_forces[:, fingers].norm(dim=-1).max(1)[0] > 1.)
E, O, Z, hit = (torch.stack(x).numpy() for x in (E, O, Z, hit)); k = ~np.isnan(E) & (Z < .16)
print('base z', env.root_states[:, 2].mean().item(), 'resets', env.termination_reasons['pitch'].sum().item(), env.termination_reasons['height'].sum().item(), 'held', (~np.isnan(E)).mean(), 'goal z', Z.min(), Z.max())
print('OUT base h %.2f pitch %.0f payload %.1f: floor goals held n=%d, z %.3f-%.3f, error mm median %.1f mean %.1f p95 %.1f, >50mm %.1f%%, orientation median %.1f deg, gripper touching ground %.1f%%' % (
    height, pitch, payload, k.sum(), Z[k].min(), Z[k].max(), 1e3 * np.median(E[k]), 1e3 * E[k].mean(), 1e3 * np.quantile(E[k], .95), 100 * (E[k] > .05).mean(), 57.3 * np.median(O[k]), 100 * hit[k].mean()))

w=torch.stack(RW).numpy(); f=torch.stack(FL).numpy(); print('REWARD h %.3f pitch %.0f held floor %.3f'%(height,pitch,w[k].mean()))
