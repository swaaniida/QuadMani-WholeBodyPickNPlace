"""Shoulder margin at floor goals. python3 fr.py OUT CK SEED DELAY MODE REPS      (cwd: code copy)
MODE fixed: nominal robot, fixed goals; shift: the same with the leg targets moved to another lean / height; train: conditions and goals of training."""
import isaacgym, sys, time, math, os, xml.etree.ElementTree as ET, numpy as np, torch
from isaacgym.torch_utils import quat_rotate_inverse, quat_mul, quat_conjugate
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat, orientation_error, rotation_vector
from as2rebot.configs import configs, options
from as2rebot.run import build_model, make_env
torch.set_num_threads(1); OUT, CK, SEED, DELAY, MODE, REPS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6])
d = torch.load(CK, map_location='cpu'); ref = torch.load('../../frm/ck/HW2c_8000.pt', map_location='cpu')['options']      # one robot, arm control and reward for every policy
opt = {**options('V'), **{k: v for k, v in ref.items() if k in options('V')}}; fixed = MODE != 'train'
ZD = [(.05, .35), (.05, .45), (.05, .50), (.05, .55), (.15, .45), (.15, .55)] if MODE == 'fixed' else [(.05, .35), (.05, .45), (.05, .55)]; V = [0., .4]
if MODE == 'shift': SH = [(p, 0.) for p in (-4, -2, 0, 2, 4, 7)] + [(0, h) for h in (-.03, -.015, .015, .03)]
else: SH = [(0, 0.)]
cases = [(s, g, v) for s in range(len(SH)) for g in range(len(ZD)) for v in range(2) for _ in range(REPS)] if fixed else [(0, 0, 0)] * REPS; N = len(cases); opt['num_envs'] = N
if fixed: opt['terrain'] = 'flat'; opt['leg_friction'] = 0.
cfg, tr = configs(opt, SEED)
if fixed:
    cfg.env.teleop_mode = True; cfg.env.episode_length_s = 10000; cfg.domain_rand.push_robots = False
    for f in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + f, False)
else: cfg.terrain.num_rows = cfg.terrain.num_cols = 8; cfg.terrain.border_size = 10
env = make_env(cfg, SEED, 'cpu'); x = d['model_state_dict'].get('critic.state_weight'); tr.policy.num_critic_state = 0 if x is None else x.size(0); m = build_model(tr, 'cpu'); m.load_state_dict(d['model_state_dict'], strict=True); m.eval()
CZ = float(cfg.goal_ee.sphere_center.z_invariant_offset); shift = torch.zeros(N, 18)
if fixed:
    goal = torch.tensor([[np.hypot(q, CZ - z), -np.arcsin((CZ - z) / np.hypot(q, CZ - z)), 0.] for z, q in ZD], dtype=torch.float)[[c[1] for c in cases]]; cmd = torch.zeros(N, 3); cmd[:, 0] = torch.tensor([V[c[2]] for c in cases]); env._resample_commands = lambda ids: env.commands.__setitem__(ids, cmd[ids])
if MODE == 'shift':        # leg targets of a body leaning `p` deg more and standing `h` m higher, feet kept where they are
    J = {j.get('name'): [float(v) for v in j.find('origin').get('xyz').split()] for j in ET.parse(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=os.getcwd())).getroot().findall('joint')}
    L1 = abs(J['FL_calf_joint'][2]); L2 = abs((J.get('FL_foot_joint') or J['FL_foot_fixed'])[2])
    def leg(hx, p, h):
        c, s = math.cos(math.radians(p)), math.sin(math.radians(p)); x0 = hx - (L1 * math.sin(.8) + L2 * math.sin(-.8)); z0 = -(L1 * math.cos(.8) + L2 * math.cos(-.8)) - h; X = c * x0 - s * z0; Z = s * x0 + c * z0; dx, dz = X - hx, -Z
        k = -math.acos(max(-1., min(1., (dx * dx + dz * dz - L1 * L1 - L2 * L2) / (2 * L1 * L2)))); return math.atan2(-dx, dz) - math.atan2(L2 * math.sin(k), L1 + L2 * math.cos(k)), k
    sc = torch.as_tensor(env.action_scale).float().flatten(); sc = sc[:12] if len(sc) > 1 else sc.expand(12)
    for i, c in enumerate(cases):
        q = torch.zeros(12)
        for j, nm in enumerate(env.dof_names[:12]):
            if 'hip' not in nm: q[j] = leg(J[nm[:3] + 'hip_joint'][0], *SH[c[0]])[int('calf' in nm)] - leg(J[nm[:3] + 'hip_joint'][0], 0., 0.)[int('calf' in nm)]
        shift[i, :12] = env._reindex_dog((q / sc)[None])[0] * float(os.environ.get('GAIN', 1.5))
if os.environ.get('INSIDE'):       # the controller keeps its own J2 target this far inside the limit; the simulator is unchanged
    env.arm_ik.lower = env.arm_ik.lower.clone(); env.arm_ik.lower[..., 1] += float(os.environ['INSIDE']); print('IK lower', env.arm_ik.lower)
if os.environ.get('SLACK'):        # the simulator's own stop of joint 2 a little further out; the controller still keeps its target inside -3.14 rad
    for e, h in zip(env.envs, env.actor_handles): p = env.gym.get_actor_dof_properties(e, h); p['lower'][13] -= float(os.environ['SLACK']); assert env.gym.set_actor_dof_properties(e, h, p)
torch.manual_seed(SEED); np.random.seed(SEED); env.reset(); env.global_steps = 10 ** 9 if DELAY else 0
if not fixed: env.global_steps = 10 ** 9 if DELAY else 5000 * 24
start = env.init_end_ee_sphere.expand(N, 3); names = None; t0 = time.time(); fell = torch.zeros(N, dtype=torch.bool); acc = 0.; sq = 0.; cnt = 0; rows = []; W, T = (250, 350) if fixed else (250, int(os.environ.get("TT", 1500)))
lim = env.dof_pos_limits[12:18]; obs = env.get_observations()
def state():
    ground = env._termination_ground_height(); q = env.base_quat; p = torch.asin((2 * (q[:, 3] * q[:, 1] - q[:, 2] * q[:, 0])).clamp(-1, 1)) * 57.2958; r = euler_from_quat(q)[0] * 57.2958; a = env.dof_pos[:, 12:18]; req = env.arm_request
    yq = env.base_yaw_quat; f = env.rigid_body_state[:, env.feet_indices, :3] - env.root_states[:, None, :3]; f = quat_rotate_inverse(yq.repeat_interleave(4, 0), f.reshape(-1, 3)).view(N, 4, 3); g = quat_rotate_inverse(yq, env.curr_ee_goal_cart_world - env.root_states[:, :3])
    s = {'pitch': p, 'roll': r, 'height': env.root_states[:, 2] - ground, 'ee': (env.curr_ee_goal_cart_world - env.ee_pos).norm(dim=1) * 1e3, 'orn': rotation_vector(orientation_error(env.ee_goal_orn_quat, env.ee_orn)).norm(dim=1) * 57.2958,
         'm2': (a[:, 1] - lim[1, 0]) * 57.2958, 'at': (a[:, 1] < lim[1, 0] + .03).float(), 'req2': (req[:, 1] - lim[1, 0]) * 57.2958, 'vx': env.base_lin_vel[:, 0], 'cvx': env.commands[:, 0], 'cyaw': env.commands[:, 2], 'gz': env.curr_ee_goal_cart_world[:, 2] - ground, 'gr': env.curr_ee_goal_sphere[:, 0], 'gp': env.curr_ee_goal_sphere[:, 1], 'gy': env.curr_ee_goal_sphere[:, 2]}
    for i in range(6): s['a%d' % (i + 1)] = a[:, i]
    for i in range(12): s['q%d' % i] = env.dof_pos[:, i]
    for i in range(4): s['fx%d' % i], s['fy%d' % i] = f[:, i, 0], f[:, i, 1]
    o = quat_mul(quat_conjugate(yq), env.ee_goal_orn_quat)
    for i in range(3): s['g%d' % i] = g[:, i]
    for i in range(4): s['o%d' % i] = o[:, i]
    return s
with torch.no_grad():
    for i in range(W + T):
        if fixed: k = min(max((i * env.dt - 1.) / 3., 0.), 1.); env.commands[:] = cmd; env.curr_ee_goal_sphere[:] = start + k * (goal - start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal(); a = m.act_inference(env.get_observations(), hist_encoding=True) + k * shift
        else: m.act(obs, hist_encoding=True); a = m.action_mean + m.action_std * torch.randn_like(m.action_mean)
        env.meter.clear(); env.step(a); obs = env.get_observations(); fell |= env.reset_buf.bool() & (~env.time_out_buf.bool())
        if i < W: continue
        rw = env.meter.rewards[-1]; s = state()
        if names is None: names = list(s); rn = [k for k in rw if rw[k][1] != 0]
        R = torch.stack([(rw[k][0] * rw[k][1]).expand(N).float() for k in rn], 1); Y = torch.stack([s[k].float() for k in names], 1)
        if fixed: Z = torch.cat([Y, R], 1); acc = acc + Z; sq = sq + Z ** 2; cnt += 1
        elif i % 5 == 0: rows.append(torch.cat([Y[:, [names.index(k) for k in ('pitch', 'height', 'ee', 'orn', 'm2', 'at', 'req2', 'vx', 'cvx', 'cyaw', 'gz', 'gr', 'gp', 'gy', 'roll')]], R, env.reset_buf[:, None].float()], 1).clone())
if fixed: np.savez(OUT, x=(acc / cnt).numpy(), s=(sq / cnt - (acc / cnt) ** 2).clamp(min=0).sqrt().numpy(), names=names + rn, nr=len(rn), cases=np.array(cases), zd=np.array(ZD), sh=np.array(SH), fell=fell.numpy(), iter=d['iter'])
else: np.savez_compressed(OUT, x=torch.stack(rows).numpy(), names=['pitch', 'height', 'ee', 'orn', 'm2', 'at', 'req2', 'vx', 'cvx', 'cyaw', 'gz', 'gr', 'gp', 'gy', 'roll'] + rn + ['reset'], nr=len(rn), iter=d['iter'])
print('DONE', OUT, N, 'fell', int(fell.sum()), 'time %.0f' % (time.time() - t0), flush=True)
