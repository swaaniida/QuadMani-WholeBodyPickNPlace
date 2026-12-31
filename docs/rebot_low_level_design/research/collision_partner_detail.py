"""Per-file detail of collision_partner_probe.py output: partners, forces, foot of the same leg, terrain tiles. python3 collision_partner_detail.py FILE.npz"""
import sys, numpy as np
np.set_printoptions(linewidth=200, suppress=True, precision=3)
Z = np.load(sys.argv[1], allow_pickle=True); W = int(Z['W']); st, cf, ft = Z['state'][W:], Z['cf'][W:], Z['feet'][W:]; names = [str(x) for x in Z['names']]; pen, foot, ev = Z['pen'], Z['foot'], Z['ev']
roll, pitch, h, vx, wz, cx, cw, gh, ep, rst, to, X, Y, gait, spin = np.moveaxis(st, -1, 0); T, N = roll.shape; C = cf[..., pen] > .1; tot = C.sum(-1)
print('###', sys.argv[1].split('/')[-1], 'rows', T * N, 'penalized', [names[i] for i in pen])
fail = (rst > 0) & (to == 0)
soon = np.zeros_like(fail); 
for t in range(T): soon[max(0, t - 50):t + 1] |= fail[t]
tilt = np.maximum(abs(roll), abs(pitch)); se = tot.mean(0).std() / np.sqrt(N)
print('weighted collision %.3f +- %.3f (between robots) | excluding 1 s before a failure %.3f | failures/1000 %.3f' % (-10 * tot.mean(), 10 * se, -10 * tot[~soon].mean(), 1e3 * fail.mean()))
print('per half', [round(-10 * x.mean(), 3) for x in np.array_split(tot, 4)], '| tilt>30: share %.4f, part of collision %.2f' % ((tilt > 30).mean(), tot[tilt > 30].sum() / tot.sum()), '| pitch mean %.1f roll %.1f' % (pitch.mean(), abs(roll).mean()))
kind = lambda i: ('front ' if names[i][0] == 'F' else 'rear ') + names[i].split('_')[1] if names[i][:2] in ('FL', 'FR', 'RL', 'RR') else names[i]
K = sorted({kind(i) for i in pen}); print('by body (weighted):', {k: round(-10 * sum(C[..., j].mean() for j, i in enumerate(pen) if kind(i) == k), 4) for k in K}, '| per leg', {names[i]: round(-10 * C[..., j].mean(), 3) for j, i in enumerate(pen)})
for k in K:
    f = np.concatenate([cf[..., i][cf[..., i] > .1] for i in pen if kind(i) == k])
    if len(f) > 20: print('  force N %-12s n %5d p10 %.1f p50 %.0f p90 %.0f | share <1 N %.2f <10 N %.2f' % (k, len(f), *np.percentile(f, [10, 50, 90]), (f < 1).mean(), (f < 10).mean()))
# partners
nb = len(names); part = lambda b: 'ground' if b < 0 else ('box' if b >= nb else kind(b))
P = {}; hit = {}
for r in ev:
    t, e = int(r[0]) - W, int(r[1]); a, b = int(r[2]), int(r[3])
    for x, y in ((a, b), (b, a)):
        if 0 <= x < nb and x in pen: hit.setdefault((t, e, x), set()).add(part(y))
for (t, e, x), s in hit.items(): P[(kind(x), '+'.join(sorted(s)))] = P.get((kind(x), '+'.join(sorted(s))), 0) + 1
allc = sum(P.values()); print('partners (share of all penalized contacts, %d of %d explained):' % (allc, tot.sum()), {' - '.join(k): round(v / allc, 3) for k, v in sorted(P.items(), key=lambda x: -x[1])[:14]})
# same leg foot
legi = {names[i].split('_')[0]: j for j, i in enumerate(foot)}
for k in K:
    m = [(j, legi[names[i].split('_')[0]]) for j, i in enumerate(pen) if kind(i) == k and names[i].split('_')[0] in legi]
    if m:
        c = np.concatenate([C[..., j].ravel() for j, l in m]); fc = np.concatenate([(cf[..., foot[l]] > 1).ravel() for j, l in m])
        run = [0, 0]; 
        for j, l in m: d = np.diff(np.pad(C[..., j].astype(int), ((1, 0), (0, 0))), axis=0) > 0; run[0] += d.sum(); run[1] += C[..., j].sum()
        sw = np.concatenate([(((gait + [.5, 0, 0, .5][l]) % 1) > .5).ravel() for j, l in m]); wk = np.tile(((abs(cx) > .1) | (abs(cw) > .1)).ravel(), len(m))
        if c.sum() > 20: print('  %-12s foot of the same leg loaded %.2f (all time %.2f) | in swing phase when walking %.2f | mean length %.1f steps' % (k, fc[c].mean(), fc.mean(), sw[c & wk].mean(), run[1] / max(run[0], 1)))
g = lambda l, m: print('  %-20s share %.3f coll %7.3f part %.2f | pitch %5.1f |roll| %4.1f h %.3f' % (l, m.mean(), -10 * tot[m].mean(), tot[m].sum() / tot.sum(), pitch[m].mean(), abs(roll[m]).mean(), h[m].mean())) if m.sum() > 300 else None
stand = (cx == 0) & (cw == 0)
g('stand', stand); g('turn only', (abs(cx) < .2) & ~stand); g('vx .2-.5', (cx >= .2) & (cx < .5)); g('vx >.5', cx >= .5); g('floor goal <.2', gh < .2); g('goal .2-.4', (gh >= .2) & (gh < .4)); g('goal >.4', gh >= .4)
for a, b in ((-90, -25), (-25, -15), (-15, -10), (-10, -5), (-5, 0), (0, 5), (5, 90)): g('pitch %d..%d' % (a, b), (pitch > a) & (pitch <= b))
for a, b in ((0, .24), (.24, .27), (.27, .3), (.3, .33), (.33, 1)): g('height %.2f-%.2f' % (a, b), (h > a) & (h <= b))
H = Z['H']; o = Z['origin']
if H.ndim:
    ix = ((o[:, 0] + 25) / .05).astype(int); iy = ((o[:, 1] + 25) / .05).astype(int); amp = np.array([H[i - 60:i + 60, j - 60:j + 60].max() for i, j in zip(ix, iy)]) * .5
    A = np.broadcast_to(amp, tot.shape)
    for a, b in ((-1, 1), (1, 2.5), (2.5, 4), (4, 6), (6, 11)): g('bumps +-%g-%g cm' % (max(a, 0), b), (A > a) & (A <= b))
    print('  tile amplitude mean %.1f cm; part of robots above 4 cm %.2f' % (amp.mean(), (amp > 4).mean()))
