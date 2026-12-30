"""Where the collision penalty comes from, for one checkpoint under training conditions (sampled actions, randomization, pushes). No training, no W&B.
Run in the as2rebot source folder with the environment of run.sh:
  python3 collision_probe.py CHECKPOINT ROBOTS STEPS WARMUP OUT.npz [device=cpu|cuda:0] [seed=1] [terrain=rough|flat|vbc]
Works from tensors only, so CPU and GPU give the same report. The clearance test decides whether a leg contact is real:
distance between the leg's collision shape and the exact triangles of the ground. On the CPU every ground contact has a clearance of about 0."""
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
cfg, train = configs(opt, seed); env = make_env(cfg, seed, dev); model = build_model(train, dev); model.load_state_dict(d['model_state_dict'], strict=True)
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

ROW, EV, FOOT, SUP = [], [], [], []; base_check = env.check_termination; on = [False]
def check():                         # same instant as the reward, before any reset
    base_check()
    if not on[0]: return
    f = env.contact_forces.norm(dim=-1); C = f[:, pen] > .1; r, p, _ = euler_from_quat(env.base_quat); g = env._termination_ground_height(); t = len(ROW)
    ROW.append(torch.stack([C.sum(1).float(), r * 57.3, p * 57.3, env.root_states[:, 2] - g, env.commands[:, 0], env.commands[:, 2], env.curr_ee_goal_cart_world[:, 2] - g, env.episode_length_buf.float(), (env.reset_buf.bool() & ~env.time_out_buf).float()], -1).clone())
    SUP.append(torch.cat([f[:, feet], env.force_sensor_tensor[..., :3].norm(dim=-1)], -1).clone())
    if t % 10 == 0: FOOT.append((.028 - distance(env.rigid_body_state[:, feet, :3])).clone())             # foot sphere penetration
    e, k = C.nonzero(as_tuple=True)
    if len(e):
        b = pen[k]; leg = torch.tensor([legs.index(names[i].split('_')[0]) if names[i].split('_')[0] in legs else 0 for i in b.tolist()], device=dev)
        EV.append(torch.stack([torch.full_like(b, t).float(), e.float(), b.float(), f[e, b], f[e, feet[leg]], f[e][:, arm].amax(1)], -1)); EV[-1] = torch.cat([EV[-1], clearance(e, b)[:, [1, 0, 2]]], -1)
env.check_termination = check
env.reset(); env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length)); obs = env.get_observations(); torch.manual_seed(seed + 100); t0 = time.time()
with torch.no_grad():
    for t in range(T):
        on[0] = t >= W; obs = env.step(model.act(obs, False))[0]
        if t % 50 == 49: env.meter.clear()
x = torch.stack(ROW).cpu().numpy(); ev = (torch.cat(EV) if EV else torch.zeros(0, 9)).cpu().numpy(); s = torch.stack(SUP).cpu().numpy(); pf = torch.stack(FOOT).cpu().numpy() * 1e3
np.savez_compressed(out, row=x, ev=ev, sup=s, foot_penetration_mm=pf, names=np.array(names), pen=pen.cpu().numpy())
rep = lambda *a: print('OUT', *a, flush=True); rows = x.shape[0] * x.shape[1]; mg = HW['mass_kg'] * 9.81
rep(ck.split('/')[-1], opt['terrain'], dev, 'robots', n, 'steps', x.shape[0], 'sec %.0f' % (time.time() - t0), '| RewardWeighted/leg/collision %.3f' % (-10 * x[..., 0].mean()), '+- %.3f' % (10 * x[..., 0].mean(0).std() / n ** .5),
    '| falls/1000 %.3f' % (1e3 * x[..., 8].mean()), '| height %.3f pitch %.1f' % (x[..., 3].mean(), x[..., 2].mean()), '| foot force / weight: contact %.2f sensor %.2f' % (s[..., :4].sum(-1).mean() / mg, s[..., 4:].sum(-1).mean() / mg))
rep('robots with less than half weight on the feet (mean over time) %.3f' % ((s[..., :4].sum(-1).mean(0) < .5 * mg).mean()), '| foot penetration mm, contact force > 20 N: p50 %.1f p99 %.1f max %.1f' % tuple(np.percentile(pf[s[::10, :, :4] > 20], [50, 99, 100])), '| feet deeper than 10 mm %.4f, than 28 mm %.4f' % ((pf > 10).mean(), (pf > 28).mean()))
kind = {i: ('front ' if names[i][0] == 'F' else 'rear ') + names[i].split('_')[1] if names[i].split('_')[0] in legs else names[i] for i in pen.tolist()}
for k in sorted(set(kind.values())):
    e = ev[[kind[int(b)] == k for b in ev[:, 2]]] if len(ev) else ev
    if len(e): rep('%-12s collision %.3f | N p10 %.1f p50 %.0f p90 %.0f, below 1 N %.2f | foot of the leg loaded %.2f | arm also in contact %.2f, box within reach %.2f | clearance to the ground mm p10 %.1f p50 %.1f p90 %.1f, above 10 mm %.2f, below -10 mm %.2f'
        % (k, -10 * len(e) / rows, *np.percentile(e[:, 3], [10, 50, 90]), (e[:, 3] < 1).mean(), (e[:, 4] > 1).mean(), (e[:, 5] > .1).mean(), (e[:, 6] < .1).mean(), *(1e3 * np.nanpercentile(e[:, 7], [10, 50, 90]) if np.isfinite(e[:, 7]).any() else [np.nan] * 3), (e[:, 7] > .01).mean(), (e[:, 7] < -.01).mean()))
# Leg contacts that neither the ground, the arm nor the box can explain. What remains on the CPU is thigh against body or another leg.
if len(ev): m = np.isfinite(ev[:, 7]); rep('leg contacts more than 10 mm above the ground with no arm or box contact: collision %.3f of %.3f' % (-10 * ((ev[:, 7] > .01) & (ev[:, 5] <= .1) & (ev[:, 6] >= .1) & m).sum() / rows, -10 * m.sum() / rows))
# Light touches inside the 10 mm contact offset would show up as a separate group at 1-10 mm. On the CPU this group is nearly empty.
if len(ev):
    free = (ev[:, 5] <= .1) & (ev[:, 6] >= .1); part = np.array([kind[int(b)].split(' ')[-1] for b in ev[:, 2]])
    for p_ in ('calf', 'thigh'):
        for lo, hi in ((-1, -.01), (-.01, -.001), (-.001, .001), (.001, .01), (.01, 9)):
            e = ev[free & (part == p_) & (ev[:, 7] > lo) & (ev[:, 7] <= hi)]
            if len(e): rep('%-5s no arm, no box, clearance %g to %g mm: collision %.3f | N p10 %.1f p50 %.1f p90 %.0f | foot of the leg loaded %.2f' % (p_, 1e3 * lo, 1e3 * hi, -10 * len(e) / rows, *np.percentile(e[:, 3], [10, 50, 90]), (e[:, 4] > 1).mean()),
                '| closest part: upper %.2f middle %.2f next to the foot %.2f' % tuple(((e[:, 8] // 7) == q).mean() for q in range(3)) if p_ == 'calf' else '')
