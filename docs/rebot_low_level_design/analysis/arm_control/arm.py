"""Fixed-base comparison of reBot arm controllers in MuJoCo. Usage: python3 arm.py OUT.json [goals]   (needs low-level-as2rebot and mujoco on PYTHONPATH)
Plant: arm of the training URDF, 1 kHz drives. Controller: ArmIK of the training code at 50 Hz, commands arrive one step late."""
import importlib.util, json, sys, multiprocessing as mp, xml.etree.ElementTree as T
from pathlib import Path
import numpy as np, mujoco, torch
torch.set_num_threads(1)
CODE = Path(__file__).resolve().parents[4] / 'low-level-as2rebot'
spec = importlib.util.spec_from_file_location('arm_control', str(CODE / 'legged_gym/utils/arm_control.py')); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); ArmIK = module.ArmIK
URDF = CODE / 'resources/robots/as2rebot/urdf/as2rebot_training.urdf'
CHAIN = ['rebot_joint%d' % i for i in range(1, 7)] + ['rebot_end_joint']
EFFORT = np.array([27.] * 3 + [7.] * 3)
DRIVES = {'train': (np.full(6, 400.), np.full(6, 40.)), 'real': (np.array([120.] * 3 + [18.] * 3), np.array([5.] * 3 + [2.] * 3)),
          'yam': (np.array([80.] * 3 + [10.] * 3), np.array([5.] * 3 + [1.5] * 3)), 'plugin': (np.array([120.] * 3 + [30.] * 3), np.array([5.] * 3 + [2.] * 3)), 'openarm': (np.array([240.] * 3 + [25.] * 3), np.array([5.] * 3 + [.3] * 3)),      # gains used on arms with the same motors
          'low': (np.array([42.] * 3 + [10.5] * 3), np.array([5.] * 3 + [2.] * 3)), 'top': (np.array([240.] * 3 + [60.] * 3), np.array([5.] * 3 + [2.] * 3)),      # ends of the range used in training
          'mid': (np.array([250.] * 3 + [60.] * 3), np.array([5.] * 3 + [2.] * 3)), 'high': (np.array([400.] * 3 + [100.] * 3), np.array([5.] * 3 + [2.] * 3))}
CONTROL = {'P': (0, None), 'G': (1, None), 'I': (0, EFFORT), 'GI': (1, EFFORT), 'GIc': (1, np.array([3.] * 3 + [1.] * 3)), 'GIcr': (1, np.array([3.] * 3 + [1.] * 3)), 'GIcr2': (1, np.array([3.] * 3 + [1.] * 3)), 'GIcd': (1, np.array([3.] * 3 + [1.] * 3))}     # GIcd: the integral stands still while the tip is within DEAD mm of the goal
RESET = {'GIcr': 5.5, 'GIcr2': 5.7}      # the integral is emptied when the gripper opens (or 0.2 s after the object is gone)
PLANT = dict(nominal={}, camera=dict(camera=.1), load05=dict(load=.5), load1=dict(load=1.), weak=dict(scale=.9), strong=dict(scale=1.1), friction=dict(friction=1), imu=dict(imu=1.), kick=dict(kick=1), kickfriction=dict(kick=1, friction=1))
import os; ROTOR = float(os.environ.get('ROTOR', 1)); DELAY = int(os.environ.get('DELAY', 1)); LONG = float(os.environ.get('LONG', 9.5)); DEAD = float(os.environ.get('DEAD', 2.)); CASES = os.environ.get('CASES', '').split() or list(PLANT) + ['contact', 'release']     # rotor inertia factor, command delay [20 ms steps]
f = lambda s: ' '.join('%.9g' % v for v in np.atleast_1d(s))

def xml(camera=0., friction=0, table=None, drive=None, scale=1.):
    root = T.parse(str(URDF)).getroot(); joints = {j.get('name'): j for j in root.findall('joint')}; links = {l.get('name'): l for l in root.findall('link')}
    def inertial(name):
        i = links[name].find('inertial'); n = i.find('inertia'); o = i.find('origin')
        assert not np.any([float(v) for v in (o.get('rpy') or '0').split()]), name
        return '<inertial pos="%s" mass="%s" fullinertia="%s"/>' % (o.get('xyz'), i.find('mass').get('value'), ' '.join(n.get(k) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')))
    s = '<mujoco><compiler angle="radian" eulerseq="XYZ" inertiafromgeom="false"/><option timestep=".001" integrator="implicitfast"/><worldbody>'
    if table is not None: s += '<geom name="table" type="plane" size="2 2 .1" pos="0 0 %g" solref=".004 1"/>' % table
    end = 0
    for k, name in enumerate(CHAIN):
        j = joints[name]; o = j.find('origin'); child = j.find('child').get('link'); body = inertial(child)
        s += '<body name="%s" pos="%s" euler="%s">%s' % (child, o.get('xyz'), o.get('rpy'), body); end += 1
        if j.get('type') == 'revolute':
            l = j.find('limit'); s += '<joint name="%s" axis="%s" range="%s %s" limited="true" armature="%g" frictionloss="%g"/>' % (name, j.find('axis').get('xyz'), l.get('lower'), l.get('upper'), (.03 if k < 3 else .01) * ROTOR, (.6 if k < 3 else .2) * friction)
    for side in ('left', 'right'): s += '<body name="finger_%s">%s</body>' % (side, inertial('rebot_finger_%s_link' % side))
    if camera: s += '<body name="camera" pos="-.09 0 .05"><inertial pos="0 0 0" mass="%g" diaginertia="5e-5 5e-5 5e-5"/></body>' % camera
    s += '<site name="tip" pos="0 0 0"/><geom name="tip" type="sphere" size=".01"/>' + '</body>' * end
    s += '</worldbody>'
    if drive:                      # MIT drive: torque = kp (target - q) - kd dq, limited; solved implicitly so that stiff gains stay stable at 1 kHz
        s += '<actuator>' + ''.join('<position joint="%s" kp="%g" kv="%g" forcelimited="true" forcerange="%g %g"/>' % (CHAIN[k], drive[0][k] * scale, drive[1][k] * scale, -EFFORT[k] * scale, EFFORT[k] * scale) for k in range(6)) + '</actuator>'
    return s + '</mujoco>'

class Nominal:
    def __init__(self): self.m = mujoco.MjModel.from_xml_string(xml()); self.d = mujoco.MjData(self.m)
    def set(self, q): self.d.qpos[:] = q; self.d.qvel[:] = 0; mujoco.mj_forward(self.m, self.d)
    def pose(self): return self.d.site('tip').xpos.copy(), self.d.site('tip').xmat.reshape(3, 3).copy()
    def jac(self): a, b = np.zeros((3, 6)), np.zeros((3, 6)); mujoco.mj_jacSite(self.m, self.d, a, b, self.m.site('tip').id); return np.vstack([a, b])

def rotvec(R):
    q = np.zeros(4); v = np.zeros(3); mujoco.mju_mat2Quat(q, R.flatten()); mujoco.mju_quat2Vel(v, q, 1.); return v

def goals(n):
    """Joint configurations whose fingertip lies in the goal region, away from joint limits and singular poses."""
    r = np.random.RandomState(0); nom = Nominal(); out = []
    while len(out) < n:
        q = np.array([r.uniform(-.6, .6), r.uniform(-2.9, -.3), r.uniform(-2.8, -.3), r.uniform(-1.5, 1.3), r.uniform(-.4, .4), r.uniform(-.3, .3)]); nom.set(q); p, R = nom.pose()
        point = R[:, 0]             # the fingers point along +x of the end link
        if p[0] > .28 and -.38 < p[2] < .55 and .35 < np.linalg.norm(p - [0, 0, .2]) < .7 and point[0] > .2 and point[2] < .3 and np.linalg.svd(nom.jac())[1][-1] > .05 and abs(nom.d.qfrc_bias).max() < 12: out.append(q)
    return out

def run(job):
    drive, control, case, start, goal = job; kp, kd = DRIVES[drive]; use_g, cap = CONTROL[control]; plant = PLANT.get(case, {}); nom = Nominal()
    nom.set(start); p0, R0 = nom.pose(); nom.set(goal); p1, R1 = nom.pose()
    table = p1[2] - .01 if case == 'contact' else None
    m = mujoco.MjModel.from_xml_string(xml(plant.get('camera', 0.), plant.get('friction', 0), table, (kp, kd), plant.get('scale', 1.))); d = mujoco.MjData(m); tip = m.site('tip').id; load = plant.get('load', 0.) + (1. if case == 'release' else 0.)
    if case == 'contact': p0 = p1 + [0, 0, .1]; R0 = R1
    ik = ArmIK(1, *[torch.tensor(m.jnt_range[:, i], dtype=torch.float) for i in (0, 1)], torch.tensor(EFFORT, dtype=torch.float), torch.tensor(kp, dtype=torch.float), torch.tensor(kd, dtype=torch.float), .05 if cap is not None else 0.)
    if cap is not None: ik.integral_limit = torch.tensor(cap / kp, dtype=torch.float)
    nom.set(goal if case == 'contact' else start); d.qpos[:] = nom.d.qpos
    if case == 'contact':          # start above the surface: solve the start pose by iterating the kinematics
        q = goal.copy()
        for _ in range(200):
            nom.set(q); p, R = nom.pose(); q = np.clip(q + np.linalg.lstsq(nom.jac(), np.r_[p0 - p, rotvec(R0 @ R.T)], rcond=1e-3)[0], *m.jnt_range.T)
        d.qpos[:] = q
        if np.linalg.norm(p0 - p) > .002: return None
    if use_g or cap is not None: nom.set(d.qpos)
    a = np.deg2rad(plant.get('imu', 0.)); tilt = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    dR = rotvec(R1 @ R0.T); T_END = LONG if plant.get('kick') else 9.5 if case in ('contact', 'release') else 5.5; queue = [(d.qpos.copy(), nom.d.qfrc_bias.copy() * use_g)] * (DELAY + 1); log = []
    for step in range(int(T_END * 50)):
        t = step * .02; s = min(t / 1.5, 1.); goal_p = p0 + s * (p1 - p0); Rs = np.zeros(9); qs = np.zeros(4); ang = np.linalg.norm(dR)
        mujoco.mju_axisAngle2Quat(qs, dR / max(ang, 1e-9), ang * s); mujoco.mju_quat2Mat(Rs, qs); goal_R = Rs.reshape(3, 3) @ R0
        if case == 'contact': goal_p = p1 + [0, 0, .1 * (1 - s) - .03 * s] if t < 5.5 else p1 + [0, 0, -.03 + .13 * min(t - 5.5, 1.)]   # presses 30 mm into the surface, then rises within 1 s
        nom.set(d.qpos); p, R = nom.pose(); err = np.r_[goal_p - p, rotvec(goal_R @ R.T)]
        if a: nom.m.opt.gravity[:] = tilt @ [0, 0, -9.81]; mujoco.mj_forward(nom.m, nom.d)
        if case == 'release' and control in RESET and abs(t - RESET[control]) < .01: ik.integral[:] = 0.
        if control == 'GIcd': ik.integral_gain = 0. if np.linalg.norm(err[:3]) < DEAD / 1000 else .05
        ten = lambda x: torch.tensor(np.asarray(x)[None], dtype=torch.float)
        queue.append((ik.step(ten(d.qpos), ten(nom.jac()), ten(err))[0].numpy().astype(float), nom.d.qfrc_bias.copy() * use_g)); target, ff = queue[-1 - DELAY]
        w = load * 9.81 if not (case == 'release' and t >= 5.5) else 0.; w += 20. * bool(plant.get('kick') and 5.5 <= t < 5.6); force = 0.; weight = nom.jac()[:3].T @ [0, 0, -w]
        for _ in range(20):
            d.ctrl[:] = target; d.qfrc_applied[:] = plant.get('scale', 1.) * ff + weight
            mujoco.mj_step(m, d)
            for c in range(d.ncon): x = np.zeros(6); mujoco.mj_contactForce(m, d, c, x); force += x[0] / 20
        x = d.site('tip').xpos.copy(); v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, tip, v, 0)
        log.append((t, *(goal_p - x), np.linalg.norm(v[3:]), force, *np.abs(d.qfrc_actuator + d.qfrc_applied - weight), np.linalg.norm(rotvec(goal_R @ d.site('tip').xmat.reshape(3, 3).T))))
    L = np.array(log); t = L[:, 0]; e = np.linalg.norm(L[:, 1:4], axis=1) * 1000; late = (t > 4.5) & (t < 5.5)
    out = dict(drive=drive, control=control, case=case, err=e[late].mean(), down=-L[late, 3].mean() * -1000, deg=np.rad2deg(L[late, -1].mean()), shake=np.sqrt((L[late, 4] ** 2).mean()) * 1000, j2=L[late, 7].mean(), peak=L[:, 6:12].max(0).tolist())
    if plant.get('kick'):          # 20 N push for 0.1 s: movement of the tip about its resting place, before the push and after it
        z = L[:, 1:4] * 1000; end = t > LONG - 3.; rest = z[end].mean(0); off = np.linalg.norm(z - rest, axis=1); swing = lambda k: float(np.linalg.norm(np.ptp(z[k], axis=0)))
        far = np.where((t >= 5.6) & (off > 2.))[0]; out.update(before=swing(late), after=swing(end), speed=float(L[end, 4].mean() * 1000), turns=int((np.diff(np.sign(np.diff(z[end, 2]))) != 0).sum()), rest_err=float(e[end].mean()), kick=float(off[t >= 5.5].max()), settle=float(t[far[-1]] - 5.6) if len(far) else 0.)
    if case in ('contact', 'release'):
        after = t >= 5.5
        out.update(f1=L[(t > 2.4) & (t < 2.6), 5].mean(), f4=L[(t > 5.3) & (t < 5.5), 5].mean(), over=max(0., (-L[t >= (6.5 if case == 'contact' else 5.5), 3]).max() * 1000), end=e[-25:].mean())
    return out

if __name__ == '__main__':
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24; Q = goals(n + 1); jobs = [(dr, c, k, Q[i], Q[i + 1]) for dr in (os.environ.get('DRIVE_SET', '').split() or DRIVES) for c in (os.environ.get('CONTROLS', '').split() or CONTROL) for k in CASES for i in range(n)]
    with mp.Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 14) as pool: R = [r for r in pool.imap_unordered(run, jobs, 8) if r]
    json.dump(R, open(sys.argv[1], 'w'))
