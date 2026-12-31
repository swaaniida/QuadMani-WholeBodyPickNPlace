"""Derive leg gains and randomisation ranges for reBot with the formulas of low-level-as2piper-head-orin/validate_workspace.py."""
import json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, '../mujoco_mount_compare/.deps')]
import mujoco, numpy as np
from scipy.optimize import lsq_linear
SRC = os.path.join(ROOT, '../low-level/resources/robots/as2rebot/urdf/as2rebot_b601dm_thor_low_frame.urdf')
ARM_HOME = [0., -1.402, -.666, -.642, 0., 0.]; FINGER = .045; HEIGHT = .3244069024
LEGS = ('FL', 'FR', 'RL', 'RR'); JOINTS = ('hip', 'thigh', 'calf'); ARMATURE = [.026, .026, .038]

def load(path):
    text = re.sub(r'<visual>.*?</visual>', '', open(path).read(), flags=re.S)
    text = re.sub(r'<collision.*?</collision>', '', text, flags=re.S)
    text = re.sub(r'<mujoco>.*?</mujoco>', '', text, flags=re.S)
    text = re.sub(r'(<robot[^>]*>)', r'\1<mujoco><compiler fusestatic="false" inertiafromgeom="false" balanceinertia="true"/></mujoco>', text, 1)
    return mujoco.MjModel.from_xml_string(text)

def main():
    model = load(SRC); data = mujoco.MjData(model)
    adr = lambda name: model.joint(name).qposadr[0]
    free = [j for j in range(model.njnt) if model.jnt_type[j] == 0]
    data.qpos[model.jnt_qposadr[free[0]] + 3] = 1.
    for leg in LEGS:
        for joint, value in zip(JOINTS, (0., .8, -1.6)): data.qpos[adr(leg + '_' + joint + '_joint')] = value
    for i, value in enumerate(ARM_HOME, 1): data.qpos[adr('rebot_joint%d' % i)] = value
    data.qpos[adr('rebot_finger_left')] = FINGER; data.qpos[adr('rebot_finger_right')] = -FINGER
    mujoco.mj_forward(model, data)
    mass = float(model.body_mass.sum()); com = (model.body_mass[:, None] * data.xipos).sum(0) / mass
    feet = [model.body(leg + '_foot').id for leg in LEGS]; pos = data.xpos[feet]
    A = np.vstack([np.ones(4), pos[:, 0] - com[0], pos[:, 1] - com[1]])
    loads = lsq_linear(A, [mass * 9.81, 0, 0], bounds=(0, np.inf)).x
    torque = data.qfrc_bias.copy(); jp = np.zeros((3, model.nv)); jr = np.zeros((3, model.nv))
    for body, load_ in zip(feet, loads):
        mujoco.mj_jacBody(model, data, jp, jr, body); torque -= jp.T @ np.array([0, 0, load_])
    M = np.zeros((model.nv, model.nv)); mujoco.mj_fullM(model, M, data.qM)
    ids = [model.joint(leg + '_' + joint + '_joint').dofadr[0] for leg in LEGS for joint in JOINTS]
    static = np.abs(torque[ids]).reshape(4, 3).max(0); inertia = np.diag(M)[ids].reshape(4, 3).max(0) + ARMATURE
    kp = np.maximum(80, np.maximum(static / .12, inertia * (2 * np.pi * 5) ** 2)); kd = 1.4 * np.sqrt(kp * inertia)
    half = (pos.max(0) - pos.min(0))[:2] / 2; com_range = .05 * half * mass / 8.8
    out = {'mass_kg': mass, 'com_m': com.tolist(), 'static_foot_load_N': loads.tolist(), 'static_leg_torque_max_Nm': static.tolist(),
           'inertia_plus_armature_kg_m2': inertia.tolist(), 'kp': kp.tolist(), 'kd': kd.tolist(), 'armature': ARMATURE,
           'added_base_mass_kg': [0, mass * .1], 'base_com_half_range_m': [float(com_range[0]), float(com_range[1]), float(min(com_range))],
           'max_push_velocity_m_s': float(.5 * np.sqrt(HEIGHT / .5161639912)),
           'design': 'nominal sag <=0.12 rad, damping ratio 0.7, swing bandwidth 5 Hz; approximate diagonal model'}
    json.dump(out, open(os.path.join(ROOT, 'hardware.json'), 'w'), indent=2); print(json.dumps(out, indent=1))
if __name__ == '__main__': main()
