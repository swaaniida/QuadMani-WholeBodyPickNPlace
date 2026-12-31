"""V reward terms under the training goal, command, randomisation and push distribution, no exploration noise. roll.py CKPT OUT arm_ik terrain n sec [floor]"""
import sys
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import make_env, build_model
from as2rebot.configs import configs, options
ck, out, ik = sys.argv[1:4]; ter = sys.argv[4]; n = int(sys.argv[5]); sec = float(sys.argv[6]); floor=float(sys.argv[7]) if len(sys.argv)>7 else 0.
cfg, train = configs(options('V', dict(num_envs=n, terrain=ter, arm_ik=ik, leg_box='yaw', floor=floor)), 1)
if ter != 'flat': cfg.terrain.num_rows = cfg.terrain.num_cols = 10; cfg.terrain.border_size = 10
env = make_env(cfg, 1, 'cpu'); model = build_model(train, 'cpu'); model.load_state_dict(torch.load(ck, map_location='cpu')['model_state_dict']); model.eval()
NM=env.gym.get_actor_rigid_body_names(env.envs[0],env.actor_handles[0]); print('PEN',[NM[j] for j in env.penalized_contact_indices.tolist()]); rows = []; torch.manual_seed(3); env.reset(); env.global_steps = 600*24; env.meter.clear(); base = env.compute_reward
def compute():
    base(); r = {k[4:]: v * s for k, (v, s) in env.meter.rewards[-1].items()}; q = env.base_quat; g = env._termination_ground_height(); goal = env.curr_ee_goal_cart_world
    r.update(leg=env.rew_buf * 100, arm=env.arm_rew_buf * 100, pitch=torch.rad2deg(torch.asin(torch.clamp(2 * (q[:, 3] * q[:, 1] - q[:, 2] * q[:, 0]), -1, 1))), h=env.root_states[:, 2] - g, goal_h=goal[:, 2] - g,
             ee=(goal - env.ee_pos).norm(dim=-1), cmd=env.commands[:, 0], wcmd=env.commands[:, 2], vx=env.base_lin_vel[:, 0], short=env.reward_container._reward_arm_limit()[0], j2=(env.dof_pos[:, 13] < env.dof_pos_limits[13, 0] + .02).float(),
             **{'c%02d_'%j+NM[j]: (env.contact_forces[:,j].norm(dim=-1)>.1).float() for j in range(len(NM)) if 'foot' not in NM[j]},
             zmin=env.rigid_body_state[:,env.gripper_idx,2]-g, reset=(env.reset_buf & ~env.time_out_buf).float(), l=env.curr_ee_goal_sphere[:, 0], p=env.curr_ee_goal_sphere[:, 1], y=env.curr_ee_goal_sphere[:, 2], gl=env.ee_goal_sphere[:, 0], gp=env.ee_goal_sphere[:, 1], gy=env.ee_goal_sphere[:, 2])
    env.meter.clear(); rows.append({k: v.clone().float() for k, v in r.items()})
env.compute_reward = compute
with torch.no_grad():
    for i in range(int(sec / env.dt)): env.step(model.act_inference(env.get_observations(), hist_encoding=True))
X = {k: torch.stack([r[k].expand(n) for r in rows]).numpy()[int(6/env.dt):] for k in rows[0]}; np.savez_compressed(out, **X); print('OUT', ck, X['leg'].shape)
