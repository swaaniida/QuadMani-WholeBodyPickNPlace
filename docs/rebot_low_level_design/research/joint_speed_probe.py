"""Joint speeds while falling (CPU only). Run inside low-level-as2rebot with the variables of run.sh.
joint_speed_probe.py ROBOT(rebot|piper) TERRAIN(rough|flat) CHECKPOINT|zero STEPS OUT [key=value ...]
noguard=1 switches the state guard off, which otherwise resets robots above 60 rad/s. event=1: every 50 steps the trunk gets the state just before a V event (1: iteration 229, 2: iteration 356). Otherwise the robots are thrown with a random lean and spin; normal terminations stay on. Speeds are read after every 5 ms physics step."""
import sys, time, json
from collections import Counter
from isaacgym import gymapi, gymtorch, gymutil
import torch, numpy as np
from as2rebot.run import make_env, build_model
from as2rebot.configs import configs, options
from legged_gym.envs.manip_loco.manip_loco import ManipLoco
from isaacgym.torch_utils import quat_from_euler_xyz, quat_mul, quat_apply, quat_rotate_inverse
robot, terrain, ck, T, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]; kv = dict(a.split('=') for a in sys.argv[6:]); n = int(kv.get('n', 256))
import inspect, as2rebot.configs as CC
V = 'V' in CC.PRESETS and robot == 'rebot' and ck != 'zero'
o = dict(num_envs=n, terrain='flat'); o.update(robot='piper') if robot == 'piper' else None
if V: o['leg_box'] = 'yaw'
cfg, train = configs(options('V' if V else 'B0', o), int(kv.get('seed', 1)))
if terrain != 'flat': cfg.terrain.mesh_type = 'heightfield'; cfg.terrain.height = [0., .1]; cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10
if 'term' in kv: cfg.termination.r_threshold = cfg.termination.p_threshold = float(kv['term'])
if 'substeps' in kv: cfg.sim.substeps = int(kv['substeps'])
if 'floor' in kv: cfg.goal_ee.floor_fraction = float(kv['floor'])
if 'selfcol' in kv: cfg.asset.self_collisions = 1 - int(kv['selfcol'])
arm = [float(x) for x in kv['armature'].split(',')] if 'armature' in kv else None; fing = float(kv.get('finger_armature', 0))
orig = ManipLoco._process_dof_props
def props(self, p, i):
    p = orig(self, p, i)
    if arm: p['armature'][12:18] = arm
    if fing: p['armature'][18:] = fing
    if 'effort' in kv: p['effort'][12:18] = float(kv['effort'])
    if 'vlim' in kv: p['velocity'][12:18] = float(kv['vlim'])
    if 'fvlim' in kv: p['velocity'][18:] = float(kv['fvlim'])
    return p
ManipLoco._process_dof_props = props
env = make_env(cfg, 1, 'cpu'); g = env.gym; names = env.body_names; J = env.dof_names
if ck != 'zero': model = build_model(train, 'cpu'); model.load_state_dict(torch.load(ck, map_location='cpu')['model_state_dict']); model.eval()
torch.manual_seed(int(kv.get('seed', 1)) + 7); obs = env.get_observations() if (env.reset() or True) else None
sub, F, hits, JV = [], [], [], []; last = torch.zeros(n, env.num_dofs); jump = []
ct = env._compute_torques
def rec():
    global last
    v = env.dof_vel.clone(); sub.append(v.abs()); jump.append((v - last).abs()); last = v
def torques(a): rec(); return ct(a)
env._compute_torques = torques
OVER = []; REST = Counter()
def pairs(e): return sorted({'%s-%s' % tuple(sorted(('ground' if b < 0 or b >= len(names) else names[b]) for b in (x['body0'], x['body1']))) for x in g.get_env_rigid_contacts(env.envs[e]) if x['lambda'] > 0})
if hasattr(env, 'guard'):
    gc = env.guard.check
    def before():      # what the guard sees: speeds at the end of a policy step
        x = env.dof_vel[:, :18].abs() / env.dof_vel_limits[:18]
        for e in (x.amax(1) > 20).nonzero().flatten().tolist(): j = int(x[e].argmax()); OVER.append((round(float(env.dof_vel[e, j].abs()), 1), J[j], [k for k in pairs(e) if 'rebot' in k], env.root_states[e, 10:13].norm().item()))
        if 'noguard' not in kv: gc()
    env.guard.check = before
chk = env.check_termination; lim = float(kv.get('hit', 15)); LEAN = []; PM = []
def check():
    chk(); F.append(env.contact_forces.norm(dim=-1)[:, :len(names)].clone()); LEAN.append(torch.stack([env.termination_metrics['roll_rad'], env.termination_metrics['pitch_rad']], -1).clone())
    m = env.dof_vel[:, 12:18].abs().amax(1); PM.append(m.clone())
    if 'event' not in kv and len(F) % 50 == 0: [REST.update(k for k in pairs(e) if 'rebot' in k or 'piper' in k) for e in range(n)]
    JV.append(env.dof_vel[:, 12:18].abs().clone())
    for e in (m > lim).nonzero().flatten().tolist()[:6]:
        c = g.get_env_rigid_contacts(env.envs[e]); j = int(env.dof_vel[e, 12:18].abs().argmax())
        nb = lambda b: 'ground' if b < 0 or b >= len(names) else names[b]
        hits.append((float(m[e]), J[12 + j], sorted({'%s-%s' % tuple(sorted((nb(x['body0']), nb(x['body1'])))) for x in c if x['lambda'] > 0 and any(k in nb(x['body0']) + nb(x['body1']) for k in ('rebot', 'piper'))})[:6]))
env.check_termination = check
EV = int(kv.get('every', 50)); START = []; HB = [i for i, k in enumerate(names) if any(t in k for t in ('link4', 'link5', 'link6', 'end_link', 'finger', 'gripper'))]; EE = []; t0 = time.time(); ga = torch.Generator().manual_seed(11); bad = 0
with torch.no_grad():
    for i in range(T):
        if 'event' in kv:
            if i % 50 == 40:      # trunk state one step before the V event, absolute height as recorded; arm pose is whatever the policy had
                ev = torch.tensor({'1': [.2972, .05896, .3686, -.4562, .8078, .3807, -.1311, -.5631, 3.968, 2.642, -1.457], '2': [.3787, -.2425, .2945, .4606, .8015, -1.002, .02686, -.006006, -5.594, .4456, 2.975]}[kv['event']]); old = env.root_states[:, :7].clone(); qn = (ev[1:5] / ev[1:5].norm()).repeat(n, 1)
                env.root_states[:, 2] = ev[0]; env.root_states[:, 3:7] = qn; env.root_states[:, 7:13] = ev[5:]
                bp = env.rigid_body_state[:, HB, :3]; k = len(HB); e_ = lambda q: q[:, None].repeat(1, k, 1).reshape(-1, 4)
                w = quat_apply(e_(qn), quat_rotate_inverse(e_(old[:, 3:7]), (bp - old[:, None, :3]).reshape(-1, 3))).view(n, k, 3) + env.root_states[:, None, :3]
                START.append((i, w[..., 2].amin(1).clone())); g.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states))
        elif i % EV == 0:
            r = lambda k, s: (torch.rand(n, k, generator=ga) * 2 - 1) * s
            rp = r(2, .7); nose = 'nose' in kv; rp[:, 1] = .35 + rp[:, 1].abs() * .6 if nose else rp[:, 1]; q = quat_from_euler_xyz(rp[:, 0], rp[:, 1], torch.zeros(n)); env.root_states[:, 3:7] = quat_mul(env.root_states[:, 3:7], q)
            env.root_states[:, 7:9] = r(2, 1.); env.root_states[:, 9] = r(1, 1.)[:, 0]; env.root_states[:, 10:13] = r(3, 6.); env.root_states[:, 2] += 0. if nose else .08
            g.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states))
        a = torch.zeros(n, 18) if ck == 'zero' else model.act(obs, hist_encoding=False)
        obs = env.step(a)[0]; EE.append((env.ee_pos - env.curr_ee_goal_cart_world).norm(dim=-1).clone()); env.meter.clear(); bad += int((~torch.isfinite(obs)).any(1).sum())
v = torch.stack(sub).numpy(); d = torch.stack(jump).numpy(); f = torch.stack(F).numpy(); L = np.abs(torch.stack(LEAN).numpy()) * 57.3
np.savez(out, vmax=v.max((0, 1)), f=f.max((0, 1)))
P = lambda *a: print('OUT', robot, terrain, ' '.join(sys.argv[6:]) or 'base', *a, flush=True)
P('sec %.0f' % (time.time() - t0), 'nonfinite', bad, 'robot steps', n * T, 'lean>35deg share %.1f%%' % (100 * (L.max(-1) > 35).mean()))
for j in range(env.num_dofs):
    if j < 12 and J[j][:2] != 'FL': continue
    ids = [k for k in range(12) if J[k][3:] == J[j][3:]] if j < 12 else [j]
    x = v[..., ids]; y = d[..., ids]; P('joint %-20s |v| p99 %.2f p99.9 %.2f p99.99 %.2f max %.1f | change per 5 ms p99.9 %.2f max %.1f | max/limit %.1f' % (J[j], *np.percentile(x, [99, 99.9, 99.99, 100]), np.percentile(y, 99.9), y.max(), x.max() / float(env.dof_vel_limits[j])))
armb = [i for i, k in enumerate(names) if any(t in k for t in ('link5', 'link6', 'end_link', 'finger', 'gripper'))]; touch = f[..., armb].max(-1) > 1.; jv = torch.stack(JV).numpy()
P('steps with hand contact %d (%.2f%%); hand contact steps: wrist |v| p50 p99 max per joint' % (touch.sum(), 100 * touch.mean()), {J[12 + k][-6:]: [round(float(q_), 1) for q_ in np.percentile(jv[..., k][touch], [50, 99, 100])] for k in range(6)} if touch.any() else '', 'per 1000 hand contact steps: >2x %.0f >5x %.0f >20x %.1f' % tuple(1e3 * float((jv.max(-1)[touch] > 3 * k).mean()) for k in (2, 5, 20)) if touch.any() else '', '| 5 ms samples >2x %d >5x %d >20x %d' % tuple(int((v[..., 12:18].max(-1) > 3 * k).sum()) for k in (2, 5, 20)))
arms = [i for i, k in enumerate(names) if 'rebot' in k or 'piper' in k]
P('arm contact share', {names[i].replace('rebot_', '').replace('piper_', ''): round(100 * float((f[..., i] > 1).mean()), 2) for i in arms if (f[..., i] > 1).any()}, '%')
hits.sort(reverse=True); from collections import Counter
P('hits', len(hits), Counter(h[1] for h in hits).most_common(4), 'partners', Counter(p for h in hits for p in h[2]).most_common(8)); [P('  ', '%.0f rad/s' % h[0], h[1], h[2]) for h in hits[:6]]

e_ = torch.stack(EE[min(100, T // 2):]).numpy(); P('EVENT substeps', env.sim_params.substeps, 'EE error m over the later steps: mean %.4f p50 %.4f p90 %.4f' % (e_.mean(), *np.percentile(e_, [50, 90])))
if START:
    A = v[..., 12:18]; peak = []; clear = []; touchd = []; who = []
    for i, low in START:
        w = A[4 * i + 1: 4 * i + 33]; peak.append(w.max((0, 2))); who.append(w.max(0).argmax(1)); clear.append(low.numpy()); touchd.append((f[i:i + 8][..., armb] > 1).any((0, 2)))
    peak, clear, touchd, who = map(np.concatenate, (peak, clear, touchd, who))
    for name, m in (('hand clear of ground at start, then touched', (clear > .16) & touchd), ('hand clear, never touched', (clear > .16) & ~touchd), ('hand near or in ground at start', clear <= .16)):
        if m.any(): P('EVENT', name, 'n=%d' % m.sum(), 'arm joint peak in 8 steps p50 %.1f p90 %.1f p99 %.1f max %.1f' % tuple(np.percentile(peak[m], [50, 90, 99, 100])), '>15: %d >30: %d >60: %d' % tuple((peak[m] > k).sum() for k in (15, 30, 60)), Counter('j%d' % (1 + x) for x in who[m & (peak > 15)]).most_common())

pm = torch.stack(PM).numpy().ravel(); P('EVENT policy-step samples', pm.size, 'arm >15: %d >30: %d >60: %d max %.1f' % (*[(pm > k).sum() for k in (15, 30, 60)], pm.max()), '| 5 ms samples >15: %d >30: %d >60: %d max %.1f' % (*[(v[..., 12:18].max(-1) > k).sum() for k in (15, 30, 60)], v[..., 12:18].max()))
if hasattr(env, 'guard'): P('EVENT guard', 'off' if 'noguard' in kv else 'on', 'count', env.guard.count, env.guard.reasons, 'joint ratio > 20 seen:', len(OVER)); [P('EVENT   over', *x) for x in OVER[:12]]
if REST: P('EVENT arm contacts while standing/walking, %d robot samples' % (n * (T // 50)), dict(REST))
