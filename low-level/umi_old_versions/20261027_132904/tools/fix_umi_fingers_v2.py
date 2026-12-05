#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-orient the custom UMI fingers to match official PiPER finger-link direction.

Use AFTER build_as2piper_umi_actuated.py; does NOT overwrite upstream URDFs.
Python 3.8-compatible. Emits: _actuated_v2.urdf (20 DOF) and
_open_pose_v2.urdf (18 DOF for viewer ONLY), and verifies open-finger clearance.

Not a physical CAD-fit validation: fastener positions, gripper chassis clearance,
printed masses, and ground contact still require real hardware/CAD verification.
"""
from pathlib import Path
from copy import deepcopy
import os, json, math, struct
import xml.etree.ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = Path(os.environ.get('AS2PIPER_ASSET_DIR', str(ROOT / 'low-level/resources/robots/as2piper')))
ORIGINAL = ASSET/'urdf/as2piper_umi_actuated.urdf'
OUT = ASSET/'urdf/as2piper_umi_actuated_v2.urdf'
OPEN = ASSET/'urdf/as2piper_umi_open_pose_v2.urdf'
CONFIG = ROOT/'tools/umi_gripper_actuated.json'


def die(msg): raise SystemExit('ERROR: '+str(msg))
def xyz(s): return np.array([float(v) for v in s.split()], dtype=float)
def serialize(x): return ' '.join('%.9g'%float(v) for v in x)


def rpy_rotation(angles):
    r,p,y = angles
    cr,sr=math.cos(r),math.sin(r)
    cp,sp=math.cos(p),math.sin(p)
    cy,sy=math.cos(y),math.sin(y)
    return np.array([
        [cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr],
        [sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr],
        [-sp,cp*sr,cp*cr]
    ])


def read_stl_points(path):
    raw = path.read_bytes()
    if len(raw)>=84:
        n=struct.unpack_from('<I',raw,80)[0]
        if len(raw)==84+50*n:
            arr=np.zeros((3*n,3),dtype=float)
            for k in range(n):
                arr[3*k:3*k+3,:]=np.array(struct.unpack_from('<9f',raw,84+50*k+12)).reshape((3,3))
            return arr
    import re
    pat=rb'\bvertex\s+([\-+.0-9eE]+)\s+([\-+.0-9eE]+)\s+([\-+.0-9eE]+)'
    found=re.findall(pat,raw)
    if not found: die('Cannot read STL: '+str(path))
    return np.array([[float(v) for v in row] for row in found])


def get_joint(root,name):
    x=root.find("joint[@name='%s']"%name)
    if x is None:die('Joint not found: '+name)
    return x


def get_link(root,name):
    x=root.find("link[@name='%s']"%name)
    if x is None:die('Link not found: '+name)
    return x


def rotate_about_finger_z(link):
    """Rotation Rz(pi) in the gripper finger-link coordinate system.
    Official finger local -Y is the long direction; previous assembly used +Y.
    For box collisions and diagonal inertias a 180-deg rotation changes only XYZ
    signs; their shapes/tensors are unchanged by Rz(pi).
    """
    for visual in link.findall('visual'):
        origin=visual.find('origin')
        if origin is None:die('Visual origin missing')
        point=xyz(origin.get('xyz','0 0 0'))
        point[:2]*=-1
        origin.set('xyz',serialize(point))
        name=visual.get('name','')
        if name=='umi_pla':
            origin.set('rpy',serialize((math.pi/2,0,0)))
        elif name=='umi_tpu':
            origin.set('rpy',serialize((0,0,-math.pi/2)))
        else:
            die('Unexpected finger visual '+repr(name)+': refuse ambiguous rewrite')
    for collision in link.findall('collision'):
        if collision.find('geometry/box') is None:
            die('Unsupported non-box collision in UMI finger; do not rotate unverified collision')
        origin=collision.find('origin')
        if origin is None:die('Collision origin missing')
        point=xyz(origin.get('xyz','0 0 0'))
        point[:2]*=-1
        origin.set('xyz',serialize(point))
        # Rz(pi) gives identical geometry for a centered axis-aligned box.
    inertial=link.find('inertial')
    if inertial is None:die('Missing finger inertial')
    origin=inertial.find('origin')
    point=xyz(origin.get('xyz','0 0 0'))
    point[:2]*=-1
    origin.set('xyz',serialize(point))
    tensor=inertial.find('inertia')
    for attr in ('ixy','ixz','iyz'):
        if abs(float(tensor.get(attr,'0')))>1e-12:
            die('Nonzero off-diagonal inertia '+attr+'; generic transform needed')


def make_open_static(actuated, q_targets):
    root=deepcopy(actuated)
    for name, q in q_targets.items():
        j=get_joint(root,name)
        if j.get('type')!='prismatic':die('Not a prismatic joint: '+name)
        origin=j.find('origin')
        R=rpy_rotation(xyz(origin.get('rpy','0 0 0')))
        t=xyz(origin.get('xyz','0 0 0'))
        axis=xyz(j.find('axis').get('xyz'))
        origin.set('xyz',serialize(t+q*(R@axis)))
        j.set('type','fixed')
        for c in list(j):
            if c.tag in ('axis','limit','dynamics','mimic','safety_controller'):
                j.remove(c)
    return root


def finger_bounds_in_base(root, jname, linkname, q):
    joint=get_joint(root,jname)
    origin=joint.find('origin')
    R=rpy_rotation(xyz(origin.get('rpy','0 0 0')))
    t=xyz(origin.get('xyz','0 0 0'))+q*(R@xyz(joint.find('axis').get('xyz')))
    link=get_link(root,linkname)
    pts=[]
    for vis in link.findall('visual'):
        vo=vis.find('origin')
        vr=rpy_rotation(xyz(vo.get('rpy','0 0 0')))
        vt=xyz(vo.get('xyz','0 0 0'))
        mesh=vis.find('geometry/mesh')
        scale=xyz(mesh.get('scale','1 1 1'))
        stl=(ASSET/'urdf'/mesh.get('filename')).resolve()
        verts=read_stl_points(stl)*scale
        pts.append((R@((vr@verts.T).T+vt).T).T+t)
    all_points=np.vstack(pts)
    return all_points.min(0),all_points.max(0)


if not ORIGINAL.is_file():die('Generate original actuated model first: '+str(ORIGINAL))
if not CONFIG.is_file():die('Config missing: '+str(CONFIG))
cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
open1=float(cfg.get('open_finger1_m',.05))
open2=float(cfg.get('open_finger2_m',-.05))
if not (0<open1<=.05 and -.05<=open2<0):die('Need BOTH fingers open, e.g. +0.05 and -0.05')
root=ET.parse(str(ORIGINAL)).getroot()

# Stock PiPER finger points in finger-local negative Y, per stock mesh bounds.
# Fail rather than silently flipping if mesh differs from the pinned model.
stock_path=ASSET/'meshes/piper/gripper_link1.stl'
if stock_path.exists():
    points=read_stl_points(stock_path)
    mn,mx=points.min(0),points.max(0)
    print('OEM finger local STL bbox (m, assuming OEM metres):')
    print('  low :',serialize(mn))
    print('  high:',serialize(mx))
    if 0.5*(mn[1]+mx[1]) > -0.005:
        die('OEM finger mesh not predominantly -Y. Do not blindly flip; inspect model source.')
else:
    print('WARNING: OEM finger STL unavailable; direction inferred from official inertial COM y=-0.0492m.')

for i in (1,2):
    rotate_about_finger_z(get_link(root,'piper_gripper_link%d'%i))

# Update nominal TCP to point toward actual printed UMI tips in base frame.
# Still NOMINAL (not a true calibrated grasp/contact TCP).
nominal_tip_length=(float(cfg['tpu_insertion_start_mm'])*1e-3+ .11035)
base_joint_z=.138
new_tcp_z=base_joint_z-nominal_tip_length
joint=get_joint(root,'piper_umi_tcp_joint')
origin=joint.find('origin')
origin.set('xyz',serialize((0,0,new_tcp_z)))

# Verify fully open fingers are separated and their tips are aligned.
bounds=[]
for i,q in ((1,open1),(2,open2)):
    bounds.append(finger_bounds_in_base(root,'piper_gripper_joint%d'%i,
                                        'piper_gripper_link%d'%i,q))
# Both fingers should have similar Z range and should not overlap in gripper-base Y.
a,b=bounds
if a[0][1]<b[0][1]:
    sep=b[0][1]-a[1][1]
else:
    sep=a[0][1]-b[1][1]
height_err=max(abs(a[0][2]-b[0][2]),abs(a[1][2]-b[1][2]))
print('Fully-open two-finger clearance along gripper_base Y: %.2f mm'%(sep*1000))
print('Finger tip/height symmetry error: %.3f mm'%(height_err*1000))
print('Nominal TCP in gripper_base Z: %.3f mm'%(new_tcp_z*1000))
if sep<0.005:die('Two-finger meshes too close or overlapping at OPEN q (check slider axes).')
if height_err>0.002:die('Two-finger geometries are not symmetric along gripper longitudinal axis.')

dofs=[x for x in root.findall('joint') if x.get('type') in ('revolute','continuous','prismatic')]
if len(dofs)!=20:die('20-DOF invariant broken: %d'%len(dofs))
ET.ElementTree(root).write(str(OUT),encoding='utf-8',xml_declaration=True)
static=make_open_static(root,{'piper_gripper_joint1':open1,'piper_gripper_joint2':open2})
ET.ElementTree(static).write(str(OPEN),encoding='utf-8',xml_declaration=True)
ET.parse(str(OUT));ET.parse(str(OPEN))
print('Created 20-DOF simulation URDF:',OUT)
print('Created fully-open VS Code preview URDF:',OPEN)
print('NOTE: Opening q1=%.3fm, q2=%.3fm must be SET by actuator at reset + every control step.'%(open1,open2))
print('NOTE: OEM PiPER flange/gripper chassis geometry and 18 WBC DOFs unchanged.')
print('WARNING: Attachment bolts, OEM carriage contact and ground collisions are NOT CAD verified.')
