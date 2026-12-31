"""Which ground setting gives correct leg and foot contacts on the GPU? Rolls out one checkpoint, no training, no W&B.
Run in the as2rebot source folder with the environment of run.sh:
  python3 terrain_fix_probe.py CHECKPOINT ROBOTS STEPS WARMUP OUT.npz [device=cpu|cuda:0] [seed=1] [terrain=rough|vbc|mixed|mixed_trimesh|flat]
      [height=0.1] [cell=0.05] [spacing=0.075] [capsule=1|0] [offset=0.01] [substeps=1] [solver=1] [vel_iters=0]
The true contact force of the robot comes from its momentum change in the last 5 ms step: sum m (dv/dt + g). It does not use the contact record.
The contact record holds normal forces only, no friction (vertical error is 0 on flat ground, CPU), so compare vertical forces.
  record real    : 1 = the recorded force really pushed the robot, 0 = only the record is wrong
  hidden force   : force on the robot that the record does not contain"""
import sys, time
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import HW, make_env, build_model
from as2rebot.configs import configs, options
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat, quat_apply
ck, n, T, W, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
kw = dict(a.split('=', 1) for a in sys.argv[6:]); seed, dev = int(kw.get('seed', 1)), kw.get('device', 'cpu')
d = torch.load(ck, map_location='cpu'); opt = options('V', dict(terrain='rough', leg_box='yaw')); opt.update({k: v for k, v in (d.get('options') or {}).items() if v is not None}); opt['num_envs'] = n
if 'terrain' in kw: opt['terrain'] = kw['terrain']
cfg, train = configs(opt, seed)
if 'height' in kw: cfg.terrain.height = [0., float(kw['height'])]
if 'cell' in kw: cfg.terrain.horizontal_scale = float(kw['cell'])
if 'spacing' in kw: cfg.terrain.downsampled_scale = float(kw['spacing'])
if 'capsule' in kw: cfg.asset.replace_cylinder_with_capsule = bool(int(kw['capsule']))
for k, a, f in (('offset', 'contact_offset', float), ('solver', 'solver_type', int), ('vel_iters', 'num_velocity_iterations', int)):
    if k in kw: setattr(cfg.sim.physx, a, f(kw[k]))
if 'substeps' in kw: cfg.sim.substeps = int(kw['substeps'])
env = make_env(cfg, seed, dev); model = build_model(train, dev); model.load_state_dict(d['model_state_dict'], strict=True)
env.global_steps, env.common_step_counter = d['global_steps'], d['common_step_counter']
names, pen, feet, nb = env.body_names, env.penalized_contact_indices, env.feet_indices, len(env.body_names)
arm = [i for i, k in enumerate(names) if 'rebot' in k]; legs = [names[i].split('_')[0] for i in feet]
hs, vs, B = cfg.terrain.horizontal_scale, cfg.terrain.vertical_scale, cfg.terrain.border_size; H = None if cfg.terrain.mesh_type == 'plane' else env.height_samples.float() * vs; DIAG = int(cfg.terrain.mesh_type == 'heightfield')

def tri_dist(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a; d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1); d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    den = d00 * d11 - d01 ** 2; v, w = (d11 * d1 - d01 * d2) / den, (d00 * d2 - d01 * d1) / den; inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = torch.where(inside, (ap - v[..., None] * ab - w[..., None] * ac).norm(dim=-1), torch.full_like(v, 1e3))
    for s, e in ((a, b), (b, c), (c, a)):
        q = e - s; t = (((p - s) * q).sum(-1) / (q * q).sum(-1)).clamp(0, 1); best = torch.minimum(best, (p - s - t[..., None] * q).norm(dim=-1))
    return best
def distance(P):                     # signed distance of points [..., 3] to the ground surface
    if H is None: return P[..., 2]
    g = (P[..., :2] + B) / hs; c = torch.floor(g).long(); best = torch.full(P.shape[:-1], 1e3, device=P.device)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i = (c[..., 0] + di).clamp(0, H.shape[0] - 2); j = (c[..., 1] + dj).clamp(0, H.shape[1] - 2)
            V = lambda a, b: torch.stack([(i + a) * hs - B, (j + b) * hs - B, H[i + a, j + b]], -1)
            for t in (((V(0, 0), V(1, 0), V(1, 1)), (V(0, 0), V(0, 1), V(1, 1))) if DIAG == 0 else ((V(0, 0), V(1, 0), V(0, 1)), (V(1, 1), V(1, 0), V(0, 1)))): best = torch.minimum(best, tri_dist(P, *t))
    i = c[..., 0].clamp(0, H.shape[0] - 2); j = c[..., 1].clamp(0, H.shape[1] - 2); u, v = g[..., 0] - i, g[..., 1] - j; a, b, e, f = H[i, j], H[i + 1, j], H[i, j + 1], H[i + 1, j + 1]
    z = torch.where(u > v, a + u * (b - a) + v * (f - b), a + v * (e - a) + u * (f - e)) if DIAG == 0 else torch.where(u + v < 1, a + u * (b - a) + v * (e - a), f + (1 - u) * (e - f) + (1 - v) * (b - f))
    return torch.where(P[..., 2] >= z, best, -best)
# Leg collision shapes of as2rebot_training.urdf as points with a radius, in the body frame (cylinders are capsules in the simulator).
def rod(center, half, tilt, r, k=7): return [(center[0] + s * half * np.sin(tilt), 0., center[2] + s * half * np.cos(tilt), r) for s in np.linspace(-1, 1, k)]
CALF = rod((.011, 0, -.08), .025, -.285, .013) + rod((.0215, 0, -.13), .03, -.1, .012) + rod((.02, 0, -.185), .0275, .15, .012)
def box(center, size, tilt, k=(3, 3, 7)): return [(center[0] + x * np.cos(tilt) + z * np.sin(tilt), y, center[2] - x * np.sin(tilt) + z * np.cos(tilt), 0.) for x in np.linspace(-.5, .5, k[0]) * size[0] for y in np.linspace(-.5, .5, k[1]) * size[1] for z in np.linspace(-.5, .5, k[2]) * size[2]]
THIGH = box((-.02, 0, -.09), (.045, .03, .14), .1) + box((-.02, 0, -.21), (.01, .035, .04), -.77, (3, 5, 5))
def thigh_top(leg): s = -1. if leg[1] == 'L' else 1.; return [(0., s * .03 + y, 0., .04) for y in np.linspace(-.05, .05, 7)]
def clearance(e, b):                 # contacts given as robot and body index -> distance [m] of that body to the ground, to the centre of the 10 cm box, and index of the shape point closest to the ground
    out_ = torch.full((len(e), 3), float('nan'), device=dev)
    for i in pen.tolist():
        leg, part = (names[i].split('_') + [''])[:2]; m = b == i
        if part not in ('calf', 'thigh') or not m.any(): continue
        s = torch.tensor(CALF if part == 'calf' else THIGH + thigh_top(leg), dtype=torch.float, device=dev); x = env.rigid_body_state[e[m], i]
        P = quat_apply(x[:, None, 3:7].expand(-1, len(s), -1).reshape(-1, 4), s[None, :, :3].expand(len(x), -1, -1).reshape(-1, 3)).view(len(x), -1, 3) + x[:, None, :3]
        near, k = (distance(P) - s[:, 3]).min(1); out_[m] = torch.stack([near, ((P - env.box_root_state[e[m], None, :3]).norm(dim=-1) - s[:, 3]).amin(1), k.float()], -1)
    return out_


props = [env.gym.get_actor_rigid_body_properties(e, a) for e, a in zip(env.envs, env.actor_handles)]
M = torch.tensor([[p.mass for p in q] for q in props], device=dev); COM = torch.tensor([[[p.com.x, p.com.y, p.com.z] for p in q] for q in props], device=dev); mg = M.sum(1) * 9.81; dt = env.sim_params.dt
def momentum():                      # two readings of the velocity in the state tensor: of the centre of mass, or of the link frame
    x = env.rigid_body_state[:, :nb]; v = x[..., 7:10]; w = v + torch.cross(x[..., 10:13], quat_apply(x[..., 3:7].reshape(-1, 4), COM.reshape(-1, 3)).view_as(v), dim=-1)
    return torch.stack([(M[..., None] * v).sum(1), (M[..., None] * w).sum(1)])
last = [None]; torque = env._compute_torques
def before(a): last[0] = momentum(); return torque(a)          # runs right before every simulate()
env._compute_torques = before
def cell(P):                         # position inside the grid cell and slope there
    g = (P[..., :2] + B) / hs; c = torch.floor(g).long(); i = c[..., 0].clamp(0, H.shape[0] - 2); j = c[..., 1].clamp(0, H.shape[1] - 2); u = g - torch.stack([i, j], -1)
    return torch.cat([u, (torch.stack([H[i + 1, j] - H[i, j], H[i, j + 1] - H[i, j]], -1).norm(dim=-1) / hs)[..., None]], -1)
W8 = int(round(cfg.terrain.terrain_length / hs)); B8 = int(round(B / hs))
def amplitude(xy):                   # height of the bumps (half of max - min) in the 8 m tile under the robot
    if H is None: return torch.zeros(len(xy), device=dev)
    if not hasattr(env, '_amp'):
        h = H[B8:, B8:]; a, b = h.shape[0] // W8, h.shape[1] // W8; h = h[:a * W8, :b * W8].reshape(a, W8, b, W8); env._amp = (h.amax((1, 3)) - h.amin((1, 3))) / 2
    i = ((xy / hs).long() // W8); return env._amp[i[:, 0].clamp(0, env._amp.shape[0] - 1), i[:, 1].clamp(0, env._amp.shape[1] - 1)]
ROW, EV, FT, BAL = [], [], [], []; base_check = env.check_termination; on = [False]; sim_time = [0.]
def check():                         # same instant as the reward, before any reset
    base_check()
    if not on[0]: return
    t = len(ROW); F = env.contact_forces; f = F.norm(dim=-1); C = f[:, pen] > .1
    true = (momentum() - last[0]) / dt; true[..., 2] += mg; rec = F.sum(1); hidden = true - rec
    ROW.append(torch.stack([C.sum(1).float(), amplitude(env.root_states[:, :2]), (env.reset_buf.bool() & ~env.time_out_buf).float()], -1)); BAL.append(torch.cat([rec, true[0], true[1]], -1))
    P = env.rigid_body_state[:, feet, :3]; FT.append(torch.cat([(distance(P) - .028)[..., None], F[:, feet], hidden[0][:, None].expand(-1, 4, -1), cell(P) if H is not None else torch.zeros_like(P)], -1).clone())
    e, k = C.nonzero(as_tuple=True)
    if len(e):
        b = pen[k]; x = env.rigid_body_state[e, b]; EV.append(torch.cat([torch.stack([torch.full_like(b, t).float(), e.float(), b.float(), f[e][:, arm].amax(1)], -1), clearance(e, b)[:, [1, 0, 2]], F[e, b], hidden[0][e], x[:, :3], x[:, 7:10]], -1))
env.check_termination = check
env.reset(); env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length)); obs = env.get_observations(); torch.manual_seed(seed + 100); t0 = time.time()
with torch.no_grad():
    for t in range(T):
        on[0] = t >= W; obs = env.step(model.act(obs, False))[0]
        if t == W - 1: speed = n * W / (time.time() - t0)
        if t % 50 == 49: env.meter.clear()
x, bal, ft = torch.stack(ROW).cpu().numpy(), torch.stack(BAL).cpu().numpy(), torch.stack(FT).cpu().numpy(); ev = (torch.cat(EV) if EV else torch.zeros(0, 19)).cpu().numpy(); mg = mg.cpu().numpy()
np.savez_compressed(out, row=x, ev=ev, foot=ft.astype(np.float32), balance=bal, weight=mg, names=np.array(names), pen=pen.cpu().numpy())
rep = lambda *a: print('OUT', *a, flush=True); rows = x.shape[0] * n; sp = env.gym.get_sim_params(env.sim)
rep(ck.split('/')[-1], dev, ' '.join('%s=%s' % i for i in sorted(kw.items())), '| applied: %s height %s cell %.3f spacing %.3f capsule %s offset %.4f substeps %d solver %d vel_iters %d' % (cfg.terrain.mesh_type, cfg.terrain.height, cfg.terrain.horizontal_scale, cfg.terrain.downsampled_scale, cfg.asset.replace_cylinder_with_capsule, sp.physx.contact_offset, sp.substeps, sp.physx.solver_type, sp.physx.num_velocity_iterations))
err = (bal[..., 5] - bal[..., 2]) / mg
rep('whole robot, vertical force / weight: recorded %.3f true %.3f | true - recorded: p5 %.3f p50 %.3f p95 %.3f, |difference| above 0.2: %.3f of the time' % ((bal[..., 2] / mg).mean(), (bal[..., 5] / mg).mean(), *np.percentile(err, [5, 50, 95]), (abs(err) > .2).mean()))
g, F, hid = ft[..., 0] * 1e3, ft[..., 1:4], ft[..., 4:7]; N = np.linalg.norm(F, axis=-1); near = (g > -1) & (g < .5); air = (g > 2) & (g < 20); W3 = np.broadcast_to(mg[None, :, None], g.shape)
real = lambda f, h: 1 + (h * f).sum(-1) / np.maximum((f * f).sum(-1), 1e-9)
med = lambda v: float(np.median(v)) if len(v) else float('nan')
rep('feet: at the surface without force %.3f (hidden vertical force there, median %.0f N) | 2-20 mm in the air with force %.4f (record real, median %.2f, n %d) | deeper than 10 mm %.4f, 28 mm %.4f | depth p99 of loaded feet %.1f mm'
    % ((N[near] < 1).mean(), med(hid[near & (N < 1)][:, 2]), (N[air] > 1).mean(), med(real(F, hid)[air & (N > 20)]), (air & (N > 20)).sum(), (g < -10).mean(), (g < -28).mean(), np.percentile(-g[N > 20], 99)))
part = np.array([names[int(b)].split('_')[-1] for b in ev[:, 2]]) if len(ev) else np.zeros(0, str)
if len(ev):
    free = (part == 'calf') & (ev[:, 3] <= .1) & (ev[:, 4] >= .1); c = ev[:, 5] * 1e3; f, h, v = ev[:, 7:10], ev[:, 10:13], ev[:, 16:19]; s = np.linalg.norm(f, axis=-1)
    for name, m in (('in the air  > 5 mm', c > 5), ('at the surface', abs(c) <= 5), ('buried < -5 mm', c < -5)):
        m = m & free; q = f[m] / s[m][:, None] if m.any() else np.zeros((0, 3))
        rep('calf %-18s collision %.3f | N p50 %.0f | record real, median %.2f (n %d) | force angle from vertical p50 %.0f deg | speed p50 %.2f m/s, share pushed against the motion %.2f' % (name, -10 * m.sum() / rows, med(s[m]), med(real(f, h)[m & (s > 20)]), (m & (s > 20)).sum(), med(np.degrees(np.arccos(np.clip(q[:, 2], -1, 1)))), med(np.linalg.norm(v[m], axis=-1)), ((q * v[m]).sum(-1) < 0).mean() if m.any() else np.nan))
    rep('other bodies (arm, box, thigh, base): collision %.3f' % (-10 * (~free).sum() / rows))
if H is not None:
    amp = np.broadcast_to(x[..., 1][..., None], g.shape); fl = np.zeros(x.shape[:2]); k = free & (c > 5) if len(ev) else []
    if len(ev): np.add.at(fl, (ev[k, 0].astype(int), ev[k, 1].astype(int)), 1)
    for a, b in ((0, .02), (.02, .04), (.04, .06), (.06, .08), (.08, .2)):
        q, z = (x[..., 1] >= a) & (x[..., 1] < b), (amp >= a) & (amp < b)
        if q.any(): rep('bumps %2.0f-%2.0f cm | share of robots %.2f | collision %.3f, of it calves in the air %.3f | feet at the surface without force %.3f, in the air with force %.4f, deeper than 28 mm %.4f' % (a * 100, b * 100, q.mean(), -10 * x[..., 0][q].mean(), -10 * fl[q].mean(), (N[near & z] < 1).mean(), (N[air & z] > 1).mean(), (g[z] < -28).mean()))
    u = ft[..., 7:9]; edge = np.minimum(np.minimum(u, 1 - u).min(-1), abs(u[..., 0] + u[..., 1] - 1) / 2 ** .5) * hs * 1e3; sl = np.degrees(np.arctan(ft[..., 9]))
    for name, bad, base in (('feet at the surface without force', N < 1, near), ('feet in the air with force', N > 1, air)):
        rep(name, '| by distance to a cell edge or diagonal 0-2/2-5/5+ mm:', *['%.3f' % bad[base & (edge >= a) & (edge < b)].mean() for a, b in ((0, 2), (2, 5), (5, 99))], '| by slope <10/10-25/25-40/40+ deg:', *['%.3f' % bad[base & (sl >= a) & (sl < b)].mean() if (base & (sl >= a) & (sl < b)).any() else 'nan' for a, b in ((0, 10), (10, 25), (25, 40), (40, 91))])
