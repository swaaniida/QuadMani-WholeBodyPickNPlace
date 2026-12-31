"""Which body touches what while a checkpoint runs under training conditions (CPU). No training, no W&B.
python3 probe.py CHECKPOINT ROBOTS STEPS WARMUP OUT.npz [key=value ...]   keys: seed, terrain (rough|vbc|flat), piper... ; sampled actions as in training"""
import sys, time
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import HW, make_env, build_model
from as2rebot.configs import configs, options
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
ck, n, T, W, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
kw = dict(a.split('=', 1) for a in sys.argv[6:]); seed = int(kw.get('seed', 1))
d = torch.load(ck, map_location='cpu'); opt = dict(options('V'), **{k: v for k, v in (d.get('options') or {}).items() if v is not None})
opt.update(num_envs=n)
if 'terrain' in kw: opt['terrain'] = kw['terrain']
cfg, train = configs(opt, seed); env = make_env(cfg, seed, 'cpu'); pol = build_model(train, 'cpu'); pol.load_state_dict(d['model_state_dict'], strict=True)
env.global_steps = d['global_steps']; env.common_step_counter = d['common_step_counter']
names, pen = env.body_names, env.penalized_contact_indices; feet = env.feet_indices; g = env.gym
legs = [names[i].split('_')[0] for i in feet]
STATE, CF, EV, FEET = [], [], [], []; base_check = env.check_termination
def check():
    base_check(); f = env.contact_forces.norm(dim=-1); r, p, _ = euler_from_quat(env.base_quat); ground = env._termination_ground_height()
    v = env.base_lin_vel
    # robot-independent record of the instant the reward sees
    STATE.append(torch.stack([r * 57.3, p * 57.3, env.root_states[:, 2] - ground, v[:, 0], env.base_ang_vel[:, 2], env.commands[:, 0], env.commands[:, 2], env.curr_ee_goal_cart_world[:, 2] - ground,
        env.episode_length_buf.float(), env.reset_buf.float(), env.time_out_buf.float(), env.root_states[:, 0], env.root_states[:, 1], env.gait_indices, env.base_ang_vel[:, :2].norm(dim=-1)], -1).clone())
    CF.append(f.clone()); fz = env.rigid_body_state[:, feet, :3]
    FEET.append(torch.cat([fz, env.rigid_body_state[:, feet, 7:10], env._reward_foot_heights()[..., None] if hasattr(env, '_reward_foot_heights') else (fz[..., 2:] - env._reward_foot_ground_heights()[..., None])], -1).clone())
    t = len(STATE) - 1
    if t < W: return
    for e in (f[:, pen] > .1).any(1).nonzero().flatten().tolist():
        for c in g.get_env_rigid_contacts(env.envs[e]):
            if c['lambda'] <= 0: continue
            b = [int(c['body0']), int(c['body1'])]
            EV.append((t, e, b[0], b[1], float(c['lambda']), *[float(c['normal'][k]) for k in 'xyz'], *[float(c['localPos0'][k]) for k in 'xyz'], *[float(c['localPos1'][k]) for k in 'xyz'], float(c['minDist'])))
env.check_termination = check
env.reset(); [x.clear() for x in (STATE, CF, EV, FEET)]; env.meter.clear()
env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
obs = env.get_observations(); obs = obs[0] if isinstance(obs, tuple) else obs; t0 = time.time(); M = []
torch.manual_seed(seed + 100)
with torch.no_grad():
    for t in range(T):
        if t == W: env.meter.clear()
        obs = env.step(pol.act(obs, False))[0]
        if t % 200 == 199 or t == T - 1:
            if t >= W: M.append(env.meter.summary())
            env.meter.clear(); print('OUT step', t + 1, '%.0f s' % (time.time() - t0), flush=True)
np.savez_compressed(out, state=torch.stack(STATE).numpy(), cf=torch.stack(CF).numpy(), feet=torch.stack(FEET).numpy(), ev=np.array(EV, dtype=np.float32), names=np.array(names), pen=pen.numpy(), foot=feet.numpy(), origin=env.env_origins.numpy(),
    H=env.height_samples.numpy() if hasattr(env, 'height_samples') else 0, W=W, metrics=np.array([str({k: np.nanmean([m[k] for m in M if k in m]) for k in M[0]})]))
k = ['RewardWeighted/leg/collision', 'Reset/failures_per_1000_env_steps', 'Force/support_ratio', 'Force/norm_p99_N', 'Posture/height_air_m', 'Posture/pitch_air_deg', 'Posture/height_floor_m', 'Posture/pitch_floor_deg', 'Tracking/vx_rmse_m_s', 'Tracking/yaw_rmse_rad_s', 'EE/position_mean_m', 'RewardTotal/leg_before_div100']
print('OUT', ck.split('/')[-1], ' '.join('%s %.3f' % (a.split('/')[-1], np.mean([m[a] for m in M])) for a in k if a in M[0]), flush=True)
