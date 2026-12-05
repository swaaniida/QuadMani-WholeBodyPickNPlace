#!/usr/bin/env python3
# Python 3.8. Robot-asset gripper alignment using physical geometry, not screenshot guesses.
# Input: original 20-DOF URDF (not V2/V3). Output: new 20-DOF URDF + open viewer URDF.
# This is an alignment *candidate*: CAD mating fasteners and physical clearance need checking.
import json
import math
import os
import struct
import xml.etree.ElementTree as ET
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'low-level/resources/robots/as2piper'
SRC = ASSET / 'urdf/as2piper_umi_actuated.urdf'
OUT = ASSET / 'urdf/as2piper_umi_actuated_v4_candidate.urdf'
OPEN = ASSET / 'urdf/as2piper_umi_open_pose_v4_candidate.urdf'
REPORT = ROOT / 'tools/umi_v4_geometry_report.json'
RAIL = ASSET / 'meshes/piper/gripper_base.stl'


def stop(msg):
    raise SystemExit('ERROR: ' + str(msg))


def vec(s):
    return np.array([float(v) for v in s.split()], dtype=np.float64)


def fmt(a):
    return ' '.join('%.10g' % float(v) for v in a)


def rotation(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def stl_points(path):
    raw = path.read_bytes()
    if len(raw) >= 84:
        n = struct.unpack_from('<I', raw, 80)[0]
        if len(raw) == 84 + 50 * n:
            dt = np.dtype([('normal', '<f4', 3), ('triangles', '<f4', (3, 3)), ('attr', '<u2')])
            return np.frombuffer(raw, dtype=dt, count=n, offset=84)['triangles'].astype(np.float64).reshape(-1, 3)
    import re
    pattern = rb'\bvertex\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)\s+([-+.0-9eE]+)'
    vals = re.findall(pattern, raw)
    if not vals:
        stop('Not a readable STL: ' + str(path))
    return np.array([[float(x) for x in row] for row in vals], dtype=np.float64)


def named(root, tag, name):
    out = root.find("%s[@name='%s']" % (tag, name))
    if out is None:
        stop('Cannot find %s %s' % (tag, name))
    return out


def visual(root, i, part):
    link = named(root, 'link', 'piper_gripper_link%d' % i)
    return named(link, 'visual', 'umi_' + part)


def joint_frame(root, i, q):
    j = named(root, 'joint', 'piper_gripper_joint%d' % i)
    org = j.find('origin')
    R = rotation(vec(org.get('rpy', '0 0 0')))
    t = vec(org.get('xyz', '0 0 0'))
    axis = vec(j.find('axis').get('xyz'))
    return R, t + q * (R @ axis)


def body_points(root, i, part, q, points):
    v = visual(root, i, part)
    o = v.find('origin')
    RV = rotation(vec(o.get('rpy', '0 0 0')))
    tV = vec(o.get('xyz', '0 0 0'))
    RJ, tJ = joint_frame(root, i, q)
    return ((RJ @ ((RV @ points.T) + tV[:, None])) + tJ[:, None]).T


def verify_directions(root):
    print('=== CAD frame checks ===')
    for i in (1, 2):
        RJ, _ = joint_frame(root, i, .05 if i == 1 else -.05)
        p = visual(root, i, 'pla').find('origin')
        t = visual(root, i, 'tpu').find('origin')
        RP = RJ @ rotation(vec(p.get('rpy')))
        RT = RJ @ rotation(vec(t.get('rpy')))
        pla_out = RP @ np.array([0., 0., 1.])
        tpu_out = RT @ np.array([1., 0., 0.])
        tpu_inner = RT @ np.array([0., 0., -1.])
        inward = np.array([0., 1., 0.]) if i == 1 else np.array([0., -1., 0.])
        print('Finger %d: PLA U opening=%s, TPU length=%s, inward face=%s' %
              (i, fmt(pla_out), fmt(tpu_out), fmt(tpu_inner)))
        if np.dot(pla_out, [0, 0, 1]) < .999 or np.dot(tpu_out, [0, 0, 1]) < .999:
            stop('Finger %d points toward the wrist. Source must be original V1.' % i)
        if np.dot(tpu_inner, inward) < .999:
            stop('Finger %d TPU flat faces do not face each other.' % i)


def get_stl(root, i, name):
    v = visual(root, i, name)
    mesh = v.find('geometry/mesh')
    path = (ASSET / 'urdf' / mesh.get('filename')).resolve()
    if not path.is_file():
        stop('Missing mesh: ' + str(path))
    return stl_points(path) * vec(mesh.get('scale', '1 1 1'))


def kdtree_dists(src, dst):
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        stop('SciPy required for geometry matching. Install in vbc: python -m pip install --user scipy==1.10.1')
    return cKDTree(dst).query(src, workers=1)[0]


def main():
    for p in (SRC, RAIL, ASSET/'meshes/umi/umi_pla.stl', ASSET/'meshes/umi/umi_tpu.stl'):
        if not p.is_file():
            stop('Missing file: '+str(p))
    root = ET.parse(str(SRC)).getroot()
    dofs = [j for j in root.findall('joint') if j.get('type') in ('revolute','continuous','prismatic')]
    if len(dofs) != 20:
        stop('Expected source URDF with 20 actuated joints, got '+str(len(dofs)))
    verify_directions(root)

    pla = get_stl(root, 1, 'pla')
    tpu = get_stl(root, 1, 'tpu')
    rawPLA = stl_points(ASSET / 'meshes/umi/umi_pla.stl') * .001
    rawTPU = stl_points(ASSET / 'meshes/umi/umi_tpu.stl') * .001
    # U-back = PLA STL print-Z minimum, not STL print-bed XY origin.
    zmin = rawPLA[:,2].min()
    backmask = np.abs(rawPLA[:,2]-zmin) < .0007
    # We need at least several vertices on the actual back surface.
    if backmask.sum() < 10:
        stop('Cannot identify PLA backside surface from actual STL')
    backs = rawPLA[backmask]
    # Official STL may contain duplicate triangle vertices. Thin for speed.
    backs = np.unique(np.round(backs, 6), axis=0)
    if len(backs) > 1000:
        backs = backs[np.linspace(0, len(backs)-1, 1000, dtype=int)]

    # Load original OEM gripper rail in the gripper_base frame.
    rail = stl_points(RAIL)
    if np.max(np.abs(rail)) > 5:
        stop('OEM gripper STL appears to use millimetres, not metres; confirm scale')
    rail = np.unique(np.round(rail, 6), axis=0)
    print('OEM rail STL bounding box (m):',fmt(rail.min(axis=0)),fmt(rail.max(axis=0)))
    # Approximate the sliding-rail area; don't include the motor housing.
    # Y=±0.05 is OEM open-finger position; X is centered on the gripper body.
    base_mask = ((np.abs(rail[:,0]) < .05) & (np.abs(rail[:,1]) < .09) &
                 (rail[:,2] > .015) & (rail[:,2] < .205))
    rail = rail[base_mask]
    if len(rail) < 200:
        stop('Rail mesh does not have enough vertices in the predicted slider area. Model axis/scale differs.')
    
    q = {1:.05, 2:-.05}
    lateral_pos = {}
    for i in (1,2):
        R, tj = joint_frame(root, i, q[i])
        lateral_pos[i]=float(tj[1])
    # Rail contact candidates: points close to each moving carriage's Y lane.
    side_rail = {}
    for i in (1,2):
        # Use official geometry, not arbitrary z=.138 contact plane.
        mask=np.abs(rail[:,1]-lateral_pos[i])<.026
        sub=rail[mask]
        if len(sub)<80:
            stop('Insufficient OEM rail geometry near finger %d at y=%+.3fm' % (i, lateral_pos[i]))
        side_rail[i]=sub
        print('finger %d slider lane: y=%+.4fm, OEM points=%d, z range=[%.4f,%.4f]m' %
              (i,lateral_pos[i],len(sub),sub[:,2].min(),sub[:,2].max()))

    # Translate BOTH printed parts together only along their longitudinal
    # axis (finger-local Y). Rotations/PLA–TPU assembly must stay unchanged.
    # Search over mount positions along the physical rail instead of guessing.
    candidates=np.arange(-.11,.031,.001)
    scores=[]
    for delta in candidates:
        per=[]
        for i in (1,2):
            RJ, _ = joint_frame(root,i,q[i])
            v=visual(root,i,'pla')
            o=v.find('origin')
            RV=rotation(vec(o.get('rpy')))
            tV=vec(o.get('xyz'))+np.array([0.,delta,0.])
            _,tJ=joint_frame(root,i,q[i])
            surface=(RJ@((RV@backs.T)+tV[:,None])+tJ[:,None]).T
            d=kdtree_dists(surface,side_rail[i])
            # Balance both mounts, reward a real surface patch within 2mm.
            per.append((np.percentile(d,10),np.mean(d<.002),np.min(d)))
        # use 10%-quantile distance; a single coincident vertex is insufficient
        score=sum(x[0] for x in per) + .004*sum(1-x[1] for x in per) + .008*abs(delta)
        scores.append((score,delta,per))
    _,delta,per=min(scores,key=lambda x:x[0])
    print('=== Geometry-selected mount shift ===')
    print('Finger-local Y displacement (all printed parts): %+0.4fm' % delta)
    for i, (p10, frac, minval) in enumerate(per,1):
        print('finger%d rail contact: closest %.2fmm, 10th%% %.2fmm, samples within 2mm %.1f%%' %
              (i,minval*1000,p10*1000,frac*100))
    max_p10=max(x[0] for x in per)
    near_surface = all(x[0] <= .002 and x[1] >= .10 for x in per)
    if not near_surface:
        print('WARNING: OEM rail and PLA backing NOT verified in contact (10th% gap >2mm or insufficient contact patch).')
        print('WARNING: Output is a geometric candidate ONLY, not a confirmed rail mount.')

    # Apply *same* local Y correction to both UMI visuals, collision proxies,
    # inertial centers, so physically consistent with original 20-DOF layout.
    for i in (1,2):
        link=named(root,'link','piper_gripper_link%d'%i)
        for v in list(link.findall('visual'))+list(link.findall('collision'))+[link.find('inertial')]:
            if v is None: continue
            org=v.find('origin')
            if org is None:
                stop('Missing origin for finger %d element' % i)
            p=vec(org.get('xyz','0 0 0'));p[1]+=delta
            org.set('xyz',fmt(p))
    tcp_joint=named(root,'joint','piper_umi_tcp_joint')
    tcp_org=tcp_joint.find('origin')
    p=vec(tcp_org.get('xyz'));p[2]+=delta
    tcp_org.set('xyz',fmt(p))
    # Current bounds after mount correction, check symmetric separation and tip.
    transformed={}
    for i in (1,2):
        transformed[i]={k:body_points(root,i,k,q[i],rawPLA if k=='pla' else rawTPU)
                        for k in ('pla','tpu')}
    a=np.vstack(list(transformed[1].values()))
    b=np.vstack(list(transformed[2].values()))
    # Finger1 at negative Y, finger2 positive Y.
    gap=b[:,1].min()-a[:,1].max()
    tips=abs(transformed[1]['tpu'][:,2].max()-transformed[2]['tpu'][:,2].max())
    print('Open lateral full-mesh gap: %.2fmm, fingertip symmetry error: %.3fmm' %
          (gap*1000,tips*1000))
    if gap <= .005 or tips>.002:
        stop('Finger overlap or nonsymmetric tips; refused to generate v4')

    root.insert(0, ET.Comment('GEOMETRIC CANDIDATE ONLY: rail closest-point match does not prove bolt/hardware mating; DO NOT TRAIN with stock collision model.'))
    ET.ElementTree(root).write(str(OUT),encoding='utf-8',xml_declaration=True)
    fixed=deepcopy(root)
    for i in (1,2):
        j=named(fixed,'joint','piper_gripper_joint%d'%i)
        R=rotation(vec(j.find('origin').get('rpy','0 0 0')))
        org=j.find('origin')
        pos=vec(org.get('xyz')) + q[i]*(R@vec(j.find('axis').get('xyz')))
        org.set('xyz',fmt(pos))
        j.set('type','fixed')
        for child in list(j):
            if child.tag in ('axis','limit','dynamics','mimic','safety_controller'):
                j.remove(child)
    ET.ElementTree(fixed).write(str(OPEN),encoding='utf-8',xml_declaration=True)
    ET.parse(str(OUT)); ET.parse(str(OPEN))
    report={'source':str(SRC),'rail_stl':str(RAIL),'finger_local_longitudinal_shift_m':float(delta),
            'oem_mesh_nearest_surface_stats': [{'finger':i,'closest_mm':float(per[i-1][2]*1000),
                  'p10_mm':float(per[i-1][0]*1000),'fraction_within_2mm':float(per[i-1][1])} for i in (1,2)],
            'opened_gap_mm':float(gap*1000),'tip_symmetry_mm':float(tips*1000),
            'near_surface_contact_estimate':bool(near_surface),
            'constraints': 'assembly axes verified; rail nearest surface NOT a fastener/physical collision guarantee',
            'open_targets_m': {'piper_gripper_joint1':.05,'piper_gripper_joint2':-.05}}
    REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print('Created GEOMETRIC CANDIDATE:',OUT,'\nViewer:',OPEN,'\nReport:',REPORT)
    print('Estimated rail/PLA near-contact:', near_surface)
    print('CAUTION: Custom collision and true bolt contact still need CAD/real-hardware verification before RL ground-contact tests.')

if __name__=='__main__': main()
