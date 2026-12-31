"""V reward terms by bump height of the tile, training goal sampler, nominal robot. tprobe.py CKPT OUT [envs] [seconds]"""
import sys, json
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import make_env, build_model
from as2rebot.configs import configs, options
ck, out = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 384; sec = float(sys.argv[4]) if len(sys.argv) > 4 else 14.
cfg, train = configs(options('V', dict(num_envs=n, terrain='mixed')), 1)
cfg.terrain.height = [0., .1]; cfg.terrain.flat_fraction = .15; cfg.terrain.num_rows = cfg.terrain.num_cols = 10; cfg.terrain.border_size = 10
for f in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + f, False)
cfg.domain_rand.push_robots = False; cfg.env.episode_length_s = 1000
env = make_env(cfg, 1, 'cpu'); env._resample_commands = lambda ids: None
model = build_model(train, 'cpu'); model.load_state_dict(torch.load(ck, map_location='cpu')['model_state_dict']); model.eval()
kind = torch.arange(n) % 3; cmd = torch.zeros(n, 3); cmd[kind == 1, 0] = .4; cmd[kind == 2, 2] = .6 * (1 - 2 * ((torch.arange(n)[kind == 2] // 3) % 2)).float()
H = env.height_samples.float() * cfg.terrain.vertical_scale; hs, bs = cfg.terrain.horizontal_scale, cfg.terrain.border_size
def at(xy):                                 # bilinear ground height
    p = (xy + bs) / hs; i = p.floor().long().clamp(0, H.shape[0] - 2); f = (p - i).clamp(0, 1); x, y = i[..., 0], i[..., 1]
    return (H[x, y] * (1 - f[..., 0]) + H[x + 1, y] * f[..., 0]) * (1 - f[..., 1]) + (H[x, y + 1] * (1 - f[..., 0]) + H[x + 1, y + 1] * f[..., 0]) * f[..., 1]
def patch_mean(xy, r):                      # mean ground in a square around the base
    g = torch.arange(-r, r + 1e-6, .05); d = torch.stack(torch.meshgrid(g, g), -1).reshape(-1, 2); return at(xy[:, None] + d[None]).mean(1)
rows = []; torch.manual_seed(3); env.reset(); env.global_steps = 0 if 'delay0' in sys.argv else 10 ** 9; env.meter.clear(); base = env.compute_reward; last = {}
def compute():
    base(); r = {k[4:]: v * s for k, (v, s) in env.meter.rewards[-1].items()}
    q = env.base_quat; xy = env.root_states[:, :2]; g = env._termination_ground_height(); m = patch_mean(xy, .25); goal = env.curr_ee_goal_cart_world
    F = env.contact_forces[:, env.feet_indices].norm(dim=-1); fz = env.rigid_body_state[:, env.feet_indices]
    r.update(leg=env.rew_buf * 100, arm=env.arm_rew_buf * 100, pitch=torch.rad2deg(torch.asin(torch.clamp(2 * (q[:, 3] * q[:, 1] - q[:, 2] * q[:, 0]), -1, 1))),
             h_ref=env.root_states[:, 2] - g, h_mean=env.root_states[:, 2] - m, g_ref=g, g_mean=m, goal_h=goal[:, 2] - g, goal_clear=goal[:, 2] - at(goal[:, :2]),
             ee=(goal - env.ee_pos).norm(dim=-1), reset=(env.reset_buf & ~env.time_out_buf).float(), feet_on=(F > 2).float().sum(1), feet_filt=env.contact_filt.float().sum(1), load=F.sum(1), vx=env.base_lin_vel[:, 0], wz=env.base_ang_vel[:, 2],
             foot_ref=(fz[..., 2] - env._reward_foot_ground_heights() - .028)[F > 20].mean().expand(n), short=env.reward_container._reward_arm_limit()[0],
             ee_mean=(goal[:, 2] - g + m), why_pitch=env.termination_reasons['pitch'].float())
    env.meter.clear(); rows.append({k: v.clone().float() for k, v in r.items()})
env.compute_reward = compute
tile = env.env_origins[:, 2].clone()        # highest point near the tile centre = bump height
with torch.no_grad():
    for i in range(int(sec / env.dt)):
        env.commands[:, :3] = cmd; env.step(model.act_inference(env.get_observations(), hist_encoding=True))
X = {k: torch.stack([r[k] for r in rows]).numpy() for k in rows[0]}
np.savez_compressed(out, tile=tile.numpy(), kind=kind.numpy(), **X); print('OUT saved', ck, len(rows), {k: round(float(v.mean()), 3) for k, v in X.items() if k in ('leg', 'arm', 'ee', 'pitch', 'reset', 'load')})
