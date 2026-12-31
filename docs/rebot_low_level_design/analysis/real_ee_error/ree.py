"""Real-robot error sources, one group of robots per case. python3 ree.py OUT.pt SEED REPS case case ...   (cwd: code copy)
The controller (policy, IK, gravity) works from what the robot can know; the score uses the simulator's true goal and true fingertips."""
import isaacgym, sys, json, time, xml.etree.ElementTree as T, numpy as np, torch
from pathlib import Path
from isaacgym.torch_utils import quat_apply, quat_rotate_inverse, quat_from_euler_xyz, quat_mul, quat_conjugate
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat, orientation_error, rotation_vector
from as2rebot import evaluate as E
from as2rebot.configs import configs, options
from as2rebot.run import build_model, make_env
torch.set_num_threads(1); OUT, SEED, REPS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); names = sys.argv[4:]
CK = '../ck/HW2_2600.pt'; ck = torch.load(CK, map_location='cpu'); D2R = np.pi / 180
CMD = {'stand': 0., 'walk': .4}; rng = np.random.RandomState(1000 + SEED)
def unit(n): v = rng.randn(n); return v / np.linalg.norm(v)
def sgn(n): return rng.choice([-1., 1.], n)

def blank(): return dict(dq=np.zeros(6), tilt=np.zeros(2), mrot=np.zeros(3), mpos=np.zeros(3), link=np.zeros((6, 3)), dh=0., feet=0, pay=0., kt=1., fric=np.zeros(6), arm=0, leg=0, wf=0, lag=0)
def draw(name):
    p = blank()
    for part in name.split('+'):
        k, v = part.split(':') if ':' in part else (part, '0'); x = float(v) if k not in ('mc',) else v
        if k == 'base': pass
        elif k == 'zero': p['dq'] = sgn(6) * x * D2R
        elif k.startswith('J'): p['dq'][int(k[1]) - 1] = x * D2R
        elif k == 'imu': a = rng.uniform(0, 2 * np.pi); p['tilt'] = x * D2R * np.array([np.cos(a), np.sin(a)])
        elif k == 'pitch': p['tilt'] = np.array([0., x * D2R])
        elif k == 'feet': p['feet'] = 1
        elif k == 'dh': p['dh'] = float(sgn(1)[0]) * x / 1000
        elif k == 'mrot': p['mrot'] = unit(3) * x * D2R
        elif k == 'mpos': p['mpos'] = unit(3) * x / 1000
        elif k == 'link': p['link'] = np.stack([unit(3) for _ in range(6)]) * x / 1000
        elif k == 'pay': p['pay'] = x
        elif k == 'kt': p['kt'] = 1 + float(sgn(1)[0]) * x
        elif k == 'fric': p['fric'] = np.array([.3] * 3 + [.06] * 3) if x == 1 else np.array([.6] * 3 + [.2] * 3)
        elif k == 'arm': p['arm'] = int(x / 5)
        elif k == 'leg': p['leg'] = int(x / 5)
        elif k == 'wf': p['wf'] = 1; p['lag'] = int(x / 20)
        elif k == 'mc':      # independent normal draws: before / after calibration (assumed standard deviations)
            z, i, mr, mp, l, h, pay, kt, bl, fx = dict(before=(1., 1., .5, 2., .5, 10., .1, .05, .1, .2), after=(.2, .3, .1, .5, .3, 5., .05, .03, .1, .1))[x]; g = rng.randn
            p.update(dq=(g(6) * z + rng.uniform(-1, 1, 6) * bl) * D2R, tilt=g(2) * i * D2R / 2 ** .5, mrot=(g(3) * mr + g(3) * fx) * D2R / 3 ** .5, mpos=g(3) * mp / 1000 / 3 ** .5, link=g((6, 3)) if False else rng.randn(6, 3) * l / 1000 / 3 ** .5, dh=float(g()) * h / 1000, feet=1,
                     pay=float(abs(g()) * pay), kt=1 + float(g()) * kt, fric=np.array([.3] * 3 + [.06] * 3))
        else: raise ValueError(part)
    return p

cases = [(n, c, g, r) for n in names for c in CMD for g in range(8) for r in range(REPS)]; P = [draw(c[0]) for c in cases]; N = len(cases)
opt = ck['options']; cfg, train = configs(options('B0', dict(num_envs=N, terrain='flat', arm_ik=opt['arm_ik'], arm_drive=opt['arm_drive'], wrist_camera=opt['wrist_camera'])), SEED)
for flag in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + flag, False)
cfg.domain_rand.push_robots = False; cfg.env.episode_length_s = 10000; cfg.env.teleop_mode = True; cfg.env.action_delay = 3
env = make_env(cfg, SEED, 'cpu'); t32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float); A = {k: t32([p[k] for p in P]) for k in blank()}; ids = torch.arange(N)
assert env.arm_gravity and not env.global_steps
for e, a, p in zip(env.envs, env.actor_handles, P):
    if p['pay']: b = env.gym.get_actor_rigid_body_properties(e, a); b[env.gripper_idx].mass += p['pay']; assert env.gym.set_actor_rigid_body_properties(e, a, b, recomputeInertia=False)
    if p['kt'] != 1: d = env.gym.get_actor_dof_properties(e, a); d['stiffness'][12:18] *= p['kt']; d['damping'][12:18] *= p['kt']; d['effort'][12:18] *= p['kt']; assert env.gym.set_actor_dof_properties(e, a, d)
q0 = env.gym.get_actor_dof_properties(env.envs[0], env.actor_handles[0]); print('ARM', q0['stiffness'][12:18], q0['damping'][12:18], 'integral cap Nm', (env.arm_ik.integral_limit * env.arm_stiffness)[0].tolist(), 'N', N, flush=True)

# ---- forward kinematics of the robot's own model, from the URDF
root = T.parse(str(Path('resources/robots/as2rebot/urdf/as2rebot_training_camera.urdf'))).getroot(); J = {j.get('name'): j for j in root.findall('joint')}
def org(name):
    o = J[name].find('origin'); rpy = [torch.tensor([float(v)]) for v in o.get('rpy').split()]; return t32([float(v) for v in o.get('xyz').split()]).expand(N, 3), quat_from_euler_xyz(*rpy).expand(N, 4)
CH = ['rebot_joint%d' % i for i in range(1, 7)]; ORG = [org(n) for n in CH] + [org('rebot_end_joint')]; AX = [t32([float(v) for v in J[n].find('axis').get('xyz').split()]).expand(N, 3) for n in CH]; MP, MQ = org('low_adapter_to_rebot_fixed')
def rv2q(v): a = v.norm(dim=-1, keepdim=True).clamp(min=1e-12); return torch.cat([v / a * torch.sin(a / 2), torch.cos(a / 2)], -1)
def fk(q, wrong=True):
    """fingertip position, orientation and Jacobian in the body frame; `wrong`: with this robot's errors of dimensions"""
    w = float(wrong); pos = MP + w * A['mpos']; rot = quat_mul(rv2q(w * A['mrot']), MQ); ax, oo = [], []
    for i in range(6):
        p, r = ORG[i]; pos = pos + quat_apply(rot, p + (w * A['link'][:, i - 1] if i else 0.)); rot = quat_mul(rot, r); ax.append(quat_apply(rot, AX[i])); oo.append(pos); rot = quat_mul(rot, rv2q(AX[i] * q[:, i:i + 1]))
    p, r = ORG[6]; pos = pos + quat_apply(rot, p + w * A['link'][:, 5]); rot = quat_mul(rot, r)
    return pos, rot, torch.stack([torch.cat([torch.cross(a, pos - o, dim=1), a], 1) for a, o in zip(ax, oo)], 2)

# ---- what the robot believes
FOOT = [0.]       # height of the body above the ground minus height above the contact feet, filled from the baseline below
def believed():
    r, p, y = euler_from_quat(env.base_quat); q = quat_from_euler_xyz(r + A['tilt'][:, 0], p + A['tilt'][:, 1], y); h = env.root_states[:, 2].clone()
    f = env.rigid_body_state[:, env.feet_indices, :3] - env.root_states[:, None, :3]; body = quat_rotate_inverse(env.base_quat.repeat_interleave(4, 0), f.reshape(-1, 3)); z = quat_apply(q.repeat_interleave(4, 0), body).view(N, 4, 3)[..., 2]
    on = (env.contact_forces[:, env.feet_indices].norm(dim=-1) > 2.).float(); n = on.sum(1); hf = torch.where(n > 0, -(z * on).sum(1) / n.clamp(min=1), -z.min(1)[0])
    raw.append((h - hf).clone()); est = hf + FOOT[0]; h = torch.where(A['feet'] > 0, est, h) + A['dh']
    return q, h
raw = []; cmd = {'goal': None, 'orn': None}
def corrected(dpos, drot):
    q, h = believed(); qm = env.dof_pos[:, 12:18] + A['dq']; p, o, Jb = fk(qm); base = torch.stack([env.root_states[:, 0], env.root_states[:, 1], h], 1)
    ee = base + quat_apply(q, p); eo = quat_mul(q, o); jac = torch.cat([quat_apply(q.repeat_interleave(6, 0), Jb[:, k:k + 3].transpose(1, 2).reshape(-1, 3)).view(N, 6, 3).transpose(1, 2) for k in (0, 3)], 1)
    err = torch.cat([cmd['goal'] - ee, rotation_vector(orientation_error(cmd['orn'], eo))], 1); env.believed_err = err[:, :3].norm(dim=1)
    if clock[0] == 300 and not hasattr(env, 'fkcheck'):
        true = fk(env.dof_pos[:, 12:18], False); env.fkcheck = float((env.base_pos + quat_apply(env.base_quat, true[0]) - env.ee_pos).norm(dim=1).max() * 1e3), float(orientation_error(env.ee_orn, quat_mul(env.base_quat, true[1])).norm(dim=1).max())
        from legged_gym.utils.arm_control import shift_jacobian
        ref = shift_jacobian(env.ee_j_eef, -quat_apply(env.ee_orn, env.ee_com_offset)); ok = (A['dq'].abs().sum(1) + A['tilt'].abs().sum(1) + A['mrot'].abs().sum(1) + A['link'].abs().sum((1, 2)) + A['mpos'].abs().sum(1)) == 0
        print('FK check mm, rad', env.fkcheck, 'Jacobian', float((ref - jac)[ok].abs().max()) if ok.any() else None, flush=True)
    return env.arm_ik.step(qm, jac, err, None) - A['dq']
env._corrected_ik = corrected
observe = env.compute_observations
def observe_believed():
    if not hasattr(env, 'compute_ready'): return observe()
    q, h = believed(); keep = env.base_quat, env.base_pos, env.dof_pos, env.curr_ee_goal_cart_world
    env.base_quat = q; env.base_pos = torch.stack([keep[1][:, 0], keep[1][:, 1], h], 1); env.dof_pos = keep[2].clone(); env.dof_pos[:, 12:18] += A['dq']; env.curr_ee_goal_cart_world = cmd['goal']
    observe(); env.base_quat, env.base_pos, env.dof_pos, env.curr_ee_goal_cart_world = keep
env.compute_observations = observe_believed

# ---- delays (5 ms units), friction
hist = env.dof_pos[:, None, 12:18].repeat(1, 6, 1); live = {}; sub = [0]; write = env.guard.write
def guard_write(name, value, default):
    global hist
    value = write(name, value, default)
    if name == 'arm_target': hist = torch.cat([hist[:, 1:], value[:, None, 12:18]], 1); live['t'] = value = value.clone(); sub[0] = 0
    return value
env.guard.write = guard_write; torques = env._compute_torques; kp = env.arm_stiffness * A['kt'][:, None]
def age(units, n): k = units.long(); return k // 4 + (n < k % 4).long()
def compute(actions):
    n = sub[0]; sub[0] += 1; a = hist[ids, -1 - age(A['arm'], n)]
    live['t'][:, 12:18] = a - A['fric'] * torch.tanh(env.dof_vel[:, 12:18] / EPS) / kp
    return torques(env.action_history_buf[ids, -1 - age(A['leg'], n)])
import os; EPS = torch.tensor([.05] * 3 + [.1] * 3) * float(os.environ.get('EPSF', 1)); env._compute_torques = compute

# ---- goals
G = E.goals(cfg.goal_ee.sphere_center.z_invariant_offset); goal = t32([G[c[2]][1:] for c in cases]); start = env.init_end_ee_sphere.expand(N, 3); command = torch.zeros(N, 3); command[:, 0] = t32([CMD[c[1]] for c in cases])
env._resample_commands = lambda i: env.commands.__setitem__(i, command[i]); update = env._update_curr_ee_goal; clock = [0]; wf = A['wf'] > 0; walk = command[:, 0] > 0
from isaacgym.torch_utils import quat_rotate_inverse as inv
frozen = torch.zeros(N, 3); fo = torch.zeros(N, 4); past = []; PERIOD = 125; measured = torch.zeros(N, dtype=torch.bool)
def new_update():
    update(); g, o = env.curr_ee_goal_cart_world.clone(), env.ee_goal_orn_quat.clone(); i = clock[0]; by = env.base_yaw_quat; base = torch.cat([env.root_states[:, :2], torch.zeros(N, 1)], 1)
    if wf.any():
        ph = (i - 250) % PERIOD if i >= 250 else -1; shift = -.15 + .2 * min(max(ph - 25, 0) / 75., 1.) if ph >= 0 else 0.      # body-relative goal glides from 10 cm behind to 10 cm ahead, then stays fixed in the world for .5 s
        w = g + quat_apply(by, torch.tensor([[shift, 0., 0.]]).expand(N, 3)); w = torch.where(walk[:, None], w, g); hold = (ph >= 0) & (ph < 25) if i >= 250 + PERIOD else False
        if not hold: frozen[wf & walk], fo[wf & walk] = w[wf & walk], o[wf & walk]
        if i == 200: frozen[wf & ~walk], fo[wf & ~walk] = g[wf & ~walk], o[wf & ~walk]
        use = wf & (walk | (i >= 200)); g[use], o[use] = frozen[use], fo[use]; measured[:] = ~wf | (walk & bool(hold and ph >= 8)) | (~walk & (i >= 250))
    else: measured[:] = True
    env.curr_ee_goal_cart_world = g; env.ee_goal_orn_quat = o
    past.append((quat_rotate_inverse(by, g - base), quat_mul(quat_conjugate(by), o))); del past[:-8]
    L = A['lag'].long().clamp(max=len(past) - 1); rel = torch.stack([p[0] for p in past], 1)[ids, -1 - L]; ro = torch.stack([p[1] for p in past], 1)[ids, -1 - L]
    lagged = L > 0; cg, co = g.clone(), o.clone()
    if lagged.any(): cg[lagged] = (base + quat_apply(by, rel))[lagged]; co[lagged] = quat_mul(by, ro)[lagged]
    cmd['goal'], cmd['orn'] = cg, co
env._update_curr_ee_goal = new_update

d = ck; extra = d['model_state_dict'].get('critic.state_weight'); train.policy.num_critic_state = 0 if extra is None else extra.size(0); model = build_model(train, 'cpu'); model.load_state_dict(d['model_state_dict'], strict=True); model.eval()
torch.manual_seed(0); np.random.seed(0); new_update(); env.compute_ready = True; env.reset(); env.global_steps = 0; fell = torch.zeros(N, dtype=torch.bool); log = []; t0 = time.time()
with torch.no_grad():
    for i in range(int(12 / env.dt)):
        clock[0] = i; t = min(max((i * env.dt - 1.) / 3., 0.), 1.); env.commands[:] = command; env.curr_ee_goal_sphere[:] = start + t * (goal - start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal(); past.pop()
        env.step(model.act_inference(env.get_observations(), hist_encoding=True)); fell |= env.reset_buf.bool()
        if i == 140: FOOT[0] = float(torch.stack(raw[-40:]).mean()); print('FOOT mm', FOOT[0] * 1e3, 'spread', float(torch.stack(raw[-40:]).std()) * 1e3, flush=True)
        del raw[:-60]
        if i == 50: print('50 steps', time.time() - t0, flush=True)
        if i * env.dt >= 5.:
            e = quat_rotate_inverse(env.base_yaw_quat, env.curr_ee_goal_cart_world - env.ee_pos); c = (env.contact_forces[:, env.feet_indices].norm(dim=-1) > 2.).float().mean(1, keepdim=True)
            log.append(torch.cat([e, measured[:, None].float(), env.believed_err[:, None], env.base_lin_vel[:, :1], c, rotation_vector(orientation_error(env.ee_goal_orn_quat, env.ee_orn)).norm(dim=-1, keepdim=True), env.dof_vel[:, 12:18].abs().mean(1, keepdim=True)], 1))
torch.save(dict(cases=cases, params=P, log=torch.stack(log), fell=fell), OUT); print('DONE', OUT, 'fell', int(fell.sum()), 'time', time.time() - t0)
