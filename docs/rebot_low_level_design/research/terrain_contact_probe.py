"""Same motion, reward sum with and without lost foot contacts. Scripted trot/stand at a set pitch, or a checkpoint.
terrain_contact_probe.py flat|vbc stand|walk PITCH_DEG or CHECKPOINT[,more] OUT.json  (run in low-level-as2rebot with the PYTHONPATH of run.sh)"""
import sys, json
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import HW, make_env, build_model
from as2rebot.configs import configs, options
from as2rebot.evaluate import goals
terrain, motion, what, out = sys.argv[1:5]; n = 128; T = 325; SKIP = 150      # goals reached after 2 s, scored 3-6.5 s
cfg, train = configs(options('B0', dict(num_envs=n, terrain=terrain)), 1)
for f in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + f, False)
cfg.domain_rand.push_robots = False; cfg.env.teleop_mode = True; cfg.env.episode_length_s = 1000; cfg.init_state.init_vel_perturb_range = 0.
if terrain != 'flat': cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10
env = make_env(cfg, 1, 'cpu'); w = HW['mass_kg'] * 9.81
print('TERMINATION_BODIES', env.termination_contact_indices.tolist())
env._resample_commands = lambda ids: None
R = env.reward_container; feet = env.feet_indices; pen = env.penalized_contact_indices
sc = env.reward_scales
TERMS = ['tracking_contacts_shaped_force', 'feet_air_time', 'feet_drag', 'feet_jerk', 'feet_contact_forces', 'collision']
rng = torch.Generator().manual_seed(7)
class Mode:
    """mask(...) -> keep factor for feet [n,4] and penalized bodies [n,k]"""
    def __init__(s, name): s.name = name; s.last = torch.zeros(n, 4, dtype=torch.bool); s.air = torch.zeros(n, 4); s.f = None; s.robot = (torch.arange(n) % 2 == 0).float()[:, None]
    def keep(s, xy):
        if s.name in ('none', 'env'): return torch.ones(xy.shape[:2])
        if s.name == 'scale': return .5 * torch.ones(xy.shape[:2])
        if s.name == 'step': return (torch.rand(xy.shape[:2], generator=rng) > .5).float()
        if s.name == 'robot': return s.robot.expand(xy.shape[:2])
        c = torch.floor(xy / .05).long(); h = (c[..., 0] * 73856093 ^ c[..., 1] * 19349663) * 2654435761 % 4294967296   # patch: 5 cm ground cells
        return ((h >> 13) % 2).float()
    def reset(s, ids): s.last[ids] = False; s.air[ids] = 0.
    def terms(s):
        F = env.contact_forces; kf = s.keep(env.rigid_body_state[:, feet, :2]); kp = s.keep(env.rigid_body_state[:, pen, :2])
        f = F[:, feet] * kf[..., None]; norm = f.norm(dim=-1); walk = env._get_walking_cmd_mask().float()
        c = norm > 2.; filt = c | s.last; s.last = c
        first = (s.air > 0) & filt; s.air = s.air + env.dt; airt = ((s.air - .5) * first)[:, :2].sum(1) * walk; s.air = s.air * ~filt
        jerk = torch.zeros(n) if s.f is None else (f - s.f).norm(dim=-1).sum(1); s.f = f.clone(); jerk[env.episode_length_buf < 50] = 0
        d = env.desired_contact_states
        r = {'tracking_contacts_shaped_force': ((1 - d) * (1 - torch.exp(-norm ** 2 / env.cfg.rewards.gait_force_sigma))).sum(1) / 4 * walk,
             'feet_air_time': airt, 'feet_drag': (filt * env.rigid_body_state[:, feet, 7:10].abs().sum(-1)).sum(1), 'feet_jerk': jerk,
             'feet_contact_forces': (norm - env.cfg.rewards.max_contact_force).clip(min=0).sum(1) * (env.episode_length_buf > 2 / env.dt),
             'collision': (F[:, pen].norm(dim=-1) * kp > .1).float().sum(1)}
        return {k: v * sc[k] for k, v in r.items()}, norm.sum(1) / w
GOAL = torch.tensor([g[1:] for g in goals(cfg.goal_ee.sphere_center.z_invariant_offset)], dtype=torch.float).repeat(n // 8, 1)
MODES = ['none', 'scale', 'step', 'patch', 'robot']
modes, log = {}, {}
base_compute = env.compute_reward
GR = [i for i, b in enumerate(env.body_names) if 'finger' in b or b == 'rebot_end_link']
def compute():
    base_compute(); cur = env.meter.rewards[-1]
    y = {k: v * s for k, (v, s) in cur.items()}
    leg = sum(v for k, v in y.items() if k.startswith('leg/'))
    contact = sum(y['leg/' + t] for t in TERMS)
    q = env.base_quat; pitch = torch.rad2deg(torch.asin(torch.clamp(2 * (q[:, 3] * q[:, 1] - q[:, 2] * q[:, 0]), -1, 1)))
    row = {'other': leg - contact, 'arm': y['arm/tracking_ee_world'], 'pitch': pitch, 'height': env.root_states[:, 2] - env._termination_ground_height(),
           'vx': env.base_lin_vel[:, 0], 'reset': (env.reset_buf.bool() & ~env.time_out_buf).float(), 'floor': (torch.arange(n) % 8 >= 4).float()}
    row.update({'t/' + k[4:]: v for k, v in y.items() if k.startswith('leg/') and k[4:] not in TERMS})
    for m, M in modes.items():
        r, ratio = M.terms()
        row.update({m + '/' + k: v for k, v in r.items()}); row[m + '/support'] = ratio
        M.reset(env.reset_buf.nonzero().flatten())
    row.update({'env/' + k: y['leg/' + k] for k in TERMS})
    row.update({'why/' + k: v.float() for k, v in env.termination_reasons.items()})
    roll = env.termination_metrics['roll_rad']; row['rollabs'] = roll.abs() * 57.3; row['grip'] = (env.contact_forces[:, GR].norm(dim=-1).max(1)[0] > 1.).float()
    log.setdefault('rows', []).append({k: v.float().clone() for k, v in row.items()})
env.compute_reward = compute
x0, L1, L2 = .2119, .212, .21344
def leg_ik(x, z):      # sagittal plane, foot relative to hip -> thigh, calf
    d = torch.sqrt(x ** 2 + z ** 2).clamp(max=(L1 + L2) * .999); c = -(np.pi - torch.acos(((L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)).clamp(-1, 1)))
    k = torch.atan2(L2 * torch.sin(-c), L1 + L2 * torch.cos(-c)); return torch.atan2(-x, -z) + k, c
def script(theta, vx):
    d = torch.zeros(n, 12); g = torch.remainder(env.gait_indices + .04, 1.)
    h = .2964 if theta < 25 else .2964 - .001 * (theta - 25)*2; t = np.radians(theta)
    for i, (sx, ph) in enumerate(((1, .5), (1, 0.), (-1, 0.), (-1, .5))):     # FL FR RL RR
        p = torch.remainder(g + ph, 1.); X = torch.full((n,), sx * x0 * np.cos(t)); Z = torch.full((n,), -h)
        if vx is not None:
            sw = p >= .5; s = torch.where(sw, (p - .5) * 2, p * 2); A = vx * .25
            X = X + torch.where(sw, -A / 2 + A * s, A / 2 - A * s); Z = Z + torch.where(sw, .07 * torch.sin(np.pi * s), 0 * s)
        bx = X * np.cos(t) - Z * np.sin(t); bz = X * np.sin(t) + Z * np.cos(t)           # world -> body, nose down positive
        q1, q2 = leg_ik(bx - sx * x0, bz); d[:, 3 * i + 1], d[:, 3 * i + 2] = q1, q2
    a = torch.zeros(n, 18); a[:, :12] = (d - env.default_dof_pos[:12]) / env.action_scale.view(-1)[:12]
    return env._reindex_all(a)
res = {}
for item in what.split(','):
    scripted = item.lstrip('-').isdigit(); log.clear(); vx = .4 if motion == 'walk' else 0.
    if not scripted:
        model = build_model(train, 'cpu'); model.load_state_dict(torch.load(item, map_location='cpu')['model_state_dict']); model.eval()
    torch.manual_seed(3); np.random.seed(3); env.commands[:] = 0; env.commands[:, 0] = vx; env.reset(); modes.clear(); modes.update({m: Mode(m) for m in MODES}); env.meter.clear()
    if hasattr(env, 'last_contact_forces'): del env.last_contact_forces
    env.feet_air_time[:] = 0; env.last_contacts[:] = False; log.clear()
    modes.update({m: Mode(m) for m in MODES})
    start = env.init_end_ee_sphere.expand(n, 3)
    with torch.no_grad():
        for i in range(T):
            env.commands[:] = 0; env.commands[:, 0] = vx
            env.curr_ee_goal_sphere[:] = start + min(1., i / 100) * (GOAL - start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
            env.step(script(float(item) * min(1, i / 40), vx if motion == 'walk' else None) if scripted else model.act_inference(env.get_observations(), hist_encoding=True))
    X = {k: torch.stack([r[k] for r in log['rows']]) for k in log['rows'][0]}
    ok = (X['reset'].cumsum(0) == 0); ok[:SKIP] = False; alive = float((X['reset'].sum(0) == 0).float().mean())
    m = lambda k: float(X[k][ok].mean())
    err = max(abs(m('none/' + t) - m('env/' + t)) for t in TERMS)
    r = {'alive': alive, 'check_err': err, **{k: m(k) for k in X}}
    for M in MODES: r[M + '/contact'] = sum(m(M + '/' + t) for t in TERMS); r[M + '/leg'] = r['other'] + r[M + '/contact']
    for a, b in (('floor', X['floor'] > 0), ('air', X['floor'] == 0)): r['arm_' + a] = float(X['arm'][ok & b].mean()); r['pitch_' + a] = float(X['pitch'][ok & b].mean())
    first = (X['reset'].cumsum(0).cumsum(0) == 1)
    for tag, k in (('air', torch.arange(n) % 8 < 4), ('floor', torch.arange(n) % 8 >= 4)):
        ids = [i for i in range(n) if k[i] and first[:, i].any()]; t0 = [int(first[:, i].nonzero()[0]) for i in ids]
        back = lambda q, d: ['%.0f' % float(X[q][max(0, t - d), i]) for t, i in zip(t0, ids)]
        print('WHY', terrain, motion, item.split('/')[-1], tag, 'ended', len(ids), {q[4:]: int(sum(X[q][t, i] for t, i in zip(t0, ids))) for q in X if q.startswith('why/')}, 'grip contact 0.2 s before', sum(float(X['grip'][max(0, t - 10):t + 1, i].max()) for t, i in zip(t0, ids)),
              'grip contact share, all %.2f' % float(X['grip'][:, k][ok[:, k]].mean()), 'pitch 0.2 s before', ' '.join(back('pitch', 10)[:40]), '| height mm', ' '.join('%.0f' % (1e3 * float(X['height'][t, i])) for t, i in zip(t0, ids))[:160], flush=True)
    for tag, k in (('floor', torch.arange(n) % 8 >= 4), ('air', torch.arange(n) % 8 < 4)):
        z = ok[:, k]; g = lambda q: float(X[q][:, k][z].mean())
        r['by_' + tag] = {q: g(q) for q in X}; r['by_' + tag]['alive'] = float((X['reset'][:, k].sum(0) == 0).float().mean())
        for M in MODES: r['by_' + tag][M + '/leg'] = g('other') + sum(g(M + '/' + t) for t in TERMS)
    res[item.split('/')[-1]] = r
    print('OUT %s %s %s pitch %.1f h %.3f vx %.2f alive %.2f check %.1e other %.3f arm %.3f | ' % (terrain, motion, item.split('/')[-1], r['pitch'], r['height'], r['vx'], alive, err, r['other'], r['arm']) +
          ' '.join('%s sup %.2f c %.3f' % (M, r[M + '/support'], r[M + '/contact']) for M in MODES), flush=True)
json.dump(res, open(out, 'w'), indent=1)
