"""Large contact forces of a checkpoint under training conditions (sampled actions, randomization, pushes, training commands and goals).
Run in the as2rebot source folder: python3 force_probe.py TERRAIN(hf|tri|delatin|flat) CHUNK_CELLS CHECKPOINT STEPS OUT.npz [DEVICE cpu|cuda:0] [ROBOTS]
hf and tri use the same 0-10 cm height map. CHUNK_CELLS: 160 = pieces of 8 m (as trained), 100000 = one mesh.
delatin = the triangles of the PiPER runs (needs pydelatin on PYTHONPATH; use CHUNK_CELLS 100000; penetration is approximate there). No training, no W&B."""
import sys, time
from isaacgym import gymapi
import torch, numpy as np
from as2rebot.run import HW, make_env, build_model
from as2rebot.configs import configs, options
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat
terrain, chunk, ck, T, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
dev = sys.argv[6] if len(sys.argv) > 6 else 'cpu'; n = int(sys.argv[7]) if len(sys.argv) > 7 else 256; seed, BIG = 1, 600.
cfg, train = configs(options('B0', dict(num_envs=n, terrain='flat' if terrain == 'flat' else 'vbc')), seed)
if terrain != 'flat': cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10; cfg.terrain.trimesh_chunk = chunk; cfg.terrain.mesh_type = 'heightfield' if terrain == 'hf' else 'trimesh'
if terrain == 'delatin':
    import legged_gym.envs.manip_loco.manip_loco as M
    from legged_gym.utils.terrain import convert_heightfield_to_trimesh_delatin
    def convert(h, hs, vs): v, t = convert_heightfield_to_trimesh_delatin(h, hs, vs, max_error=.1); return v.astype(np.float32), t.astype(np.uint32)
    M.heightfield_chunk_to_trimesh = convert
env = make_env(cfg, seed, dev); model = build_model(train, dev); model.load_state_dict(torch.load(ck, map_location=dev)['model_state_dict']); model.eval()
hs, vs, B, R = cfg.terrain.horizontal_scale, cfg.terrain.vertical_scale, cfg.terrain.border_size, .028
H = None if terrain == 'flat' else env.height_samples.float() * vs
def tri_dist(p, a, b, c):          # exact point-triangle distance
    ab, ac, ap = b - a, c - a, p - a; d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1); d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    den = d00 * d11 - d01 ** 2; v, w = (d11 * d1 - d01 * d2) / den, (d00 * d2 - d01 * d1) / den; inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    best = torch.where(inside, (ap - v[..., None] * ab - w[..., None] * ac).norm(dim=-1), torch.full_like(v, 1e3))
    for s, e in ((a, b), (b, c), (c, a)):
        q = e - s; t = (((p - s) * q).sum(-1) / (q * q).sum(-1)).clamp(0, 1); best = torch.minimum(best, (p - s - t[..., None] * q).norm(dim=-1))
    return best
def ground(P, diag):                # P [...,3] -> signed distance to the surface, vertical surface height, slope of the cell [deg]
    if H is None: return P[..., 2], torch.zeros_like(P[..., 2]), torch.zeros_like(P[..., 2])
    g = (P[..., :2] + B) / hs; c = torch.floor(g).long(); best = torch.full(P.shape[:-1], 1e3, device=P.device)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i = (c[..., 0] + di).clamp(0, H.shape[0] - 2); j = (c[..., 1] + dj).clamp(0, H.shape[1] - 2)
            V = lambda a, b: torch.stack([(i + a) * hs - B, (j + b) * hs - B, H[i + a, j + b]], -1)
            q = ((V(0, 0), V(1, 0), V(1, 1)), (V(0, 0), V(0, 1), V(1, 1))) if diag == 0 else ((V(0, 0), V(1, 0), V(0, 1)), (V(1, 1), V(1, 0), V(0, 1)))
            for t in q: best = torch.minimum(best, tri_dist(P, *t))
    i = c[..., 0].clamp(0, H.shape[0] - 2); j = c[..., 1].clamp(0, H.shape[1] - 2); u, v = g[..., 0] - i, g[..., 1] - j
    a, b, d, e = H[i, j], H[i + 1, j], H[i, j + 1], H[i + 1, j + 1]
    if diag == 0: z = torch.where(u > v, a + u * (b - a) + v * (e - b), a + v * (d - a) + u * (e - d))
    else: z = torch.where(u + v < 1, a + u * (b - a) + v * (d - a), e + (1 - u) * (d - e) + (1 - v) * (b - e))
    slope = torch.rad2deg(torch.atan(torch.sqrt(((b - a + e - d) / 2) ** 2 + ((d - a + e - b) / 2) ** 2) / hs))
    return torch.where(P[..., 2] >= z, best, -best), z, slope
names = env.body_names; feet = env.feet_indices.cpu(); D = int(terrain == 'hf');   # diagonal of the grid cells: heightfield and mesh differ
F, PEN, X, BASE, SL, RST, EP = [], [], [], [], [], [], []; t0 = time.time()
base_check = env.check_termination
def check():                        # before any reset: force, geometry and posture belong to the same instant
    base_check(); f = env.contact_forces.norm(dim=-1); P = env.rigid_body_state[:, feet, :3]
    s0, z, sl = ground(P, D)
    r, p, _ = euler_from_quat(env.base_quat)
    F.append(f.cpu().clone()); PEN.append((R - s0).cpu()); SL.append(sl.cpu()); X.append(torch.cat([P, env.rigid_body_state[:, feet, 7:10]], -1).cpu().clone())
    BASE.append(torch.stack([r * 57.3, p * 57.3, env.root_states[:, 2] - env._termination_ground_height(), env.root_states[:, 0], env.root_states[:, 1], env.dof_vel.abs().max(1)[0], env.root_states[:, 10:13].norm(dim=-1), env.obs_buf.abs().max(1)[0]], -1).cpu().clone())
    RST.append((env.reset_buf.bool() & ~env.time_out_buf).cpu().clone()); EP.append(env.episode_length_buf.cpu().clone())
env.check_termination = check
env.reset(); env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length)); env.meter.clear()
obs = env.get_observations(); [x.clear() for x in (F, PEN, X, BASE, SL, RST, EP)]
torch.manual_seed(seed + 100); PUSH = 60; env.common_step_counter = int(env.push_interval) - PUSH      # all robots are pushed together, every 8 s as in training
with torch.no_grad():
    for i in range(T):
        a = model.act(obs, hist_encoding=False)
        obs = env.step(a)[0]; env.meter.clear() if i % 50 == 49 else None
        if not torch.isfinite(obs).all(): print('OUT NON-FINITE observation at step', i, 'robots', (~torch.isfinite(obs)).any(1).nonzero().flatten().tolist()[:20], flush=True); break
S = lambda v: np.nan_to_num(torch.stack(v).numpy(), nan=0., posinf=1e9, neginf=-1e9) if v[0].is_floating_point() else torch.stack(v).numpy()
f, pen, x, b, rst, ep, slope = S(F), S(PEN), S(X), S(BASE), S(RST), S(EP), S(SL); ff = f[:, :, feet.numpy()]; c = ff > 20; big = ff > BIG; spin = b[..., 6]
np.savez(out, f=f, pen=pen, x=x, base=b, slope=slope, rst=rst, ep=ep, names=np.array(names), feet=feet.numpy())
q = lambda v, k=1.: ' '.join('%.4g' % (k * a) for a in np.percentile(v, [50, 95, 99, 99.9, 100])) if v.size else '-'
rep = lambda *a: print('OUT', terrain, chunk, dev, *a, flush=True)
body = [i for i, k in enumerate(names) if 'rebot' not in k and any(t in k for t in ('thigh', 'calf', 'base_link'))]
rep('sec %.0f' % (time.time() - t0), 'robots', n, 'steps', T, 'support %.2f' % (ff.sum(-1).mean() / HW['mass_kg'] / 9.81), 'failures/1000 %.2f' % (1e3 * rst.mean()), 'collision count %.3f' % (f[:, :, body] > .1).sum(-1).mean(),
    'height %.3f pitch %.1f' % (b[..., 2].mean(), b[..., 1].mean()))
W = lambda a, lo, hi: a[lo:hi].mean() if hi > lo else float('nan')
rep('push at step', PUSH, '| before / 0-1 s / 1-5 s after: failures/1000', ' '.join('%.2f' % (1e3 * W(rst, *w)) for w in ((0, PUSH), (PUSH, PUSH + 50), (PUSH + 50, PUSH + 250))), '| collision', ' '.join('%.3f' % W((f[:, :, body] > .1).sum(-1), *w) for w in ((0, PUSH), (PUSH, PUSH + 50), (PUSH + 50, PUSH + 250))),
    '| foot p99 N', ' '.join('%.0f' % np.percentile(ff[a:b_], 99) for a, b_ in ((0, PUSH), (PUSH, PUSH + 50), (PUSH + 50, PUSH + 250))), '| base spin max rad/s %.0f' % spin.max())
rep('foot N p50 95 99 99.9 max:', q(ff), '| p99 FL FR RL RR', [round(float(np.percentile(ff[..., k], 99))) for k in range(4)], '| share >600 N %.4f%%' % (100 * big.mean()))
rep('penetration mm of loaded feet p50 95 99 99.9 max:', q(pen[c], 1e3), '| feet with centre below ground %.4f%%' % (100 * (pen > R).mean()))
rep('bodies >600 N', {names[i]: int((f[:, :, i] > BIG).sum()) for i in range(f.shape[2]) if (f[:, :, i] > BIG).any()})
if big[1:].any():
    k = big[1:]; m = big.any(-1); rep('at >600 N: unloaded one step before %.0f%%, foot vz one step before %.2f m/s, lasts one step %.0f%%, penetration mm p50 %.1f max %.1f, slope %.0f deg (all contacts %.0f), first 0.5 s of episode %.0f%%, robots %d' % (100 * (ff[:-1][k] < 20).mean(),
        np.median(x[:-1, :, :, 5][k]), 100 * (~big[1:][big[:-1]]).mean(), 1e3 * np.median(pen[big]), 1e3 * pen[big].max(), np.median(slope[big]), np.median(slope[c]), 100 * (ep[m] < 25).mean(), m.any(0).sum()))
if H is not None:
    s = min(chunk, 160) * hs; edge = lambda p: np.minimum((p + B) % s, s - (p + B) % s); e = np.minimum(edge(x[..., 0]), edge(x[..., 1]))
    for lo, hi in ((0, .03), (.03, .1), (.1, 1e3)):
        k = (e >= lo) & (e < hi) & c
        if k.any(): rep('distance to %.0f m grid line %.2f-%.2f m: contacts %d p99 %.0f N, >600 N %.3f%%' % (s, lo, hi, k.sum(), np.percentile(ff[k], 99), 100 * (ff[k] > BIG).mean()))
