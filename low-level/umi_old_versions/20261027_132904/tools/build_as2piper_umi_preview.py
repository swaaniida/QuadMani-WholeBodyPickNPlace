#!/usr/bin/env python3
"""Create an AS2+PiPER URDF with *preview* UMI fingertip meshes.

Run inside /data/team/users/suhwan/vbc-as2piper/tools.

Safe-by-design: does not modify as2piper.urdf or any existing gripper
preview; does not modify the VBC baseline or any training config.

The PLA and TPU parts were exported in 3D-printer coordinates. We align their
bounding boxes to nominal finger frames for DISPLAY, not as measured CAD
assembly. `tools/umi_gripper_assembly.json` holds adjustable offsets.

The finger prismatic joints are frozen in this 18-DOF preview. DO NOT use it
for contact RL, grasping or ground reach validation until the parts' CAD
transforms, finger mass/inertia, collisions and open/close travel are verified.
"""
from __future__ import print_function
from pathlib import Path
from copy import deepcopy
import json
import os
import math
import shutil
import struct
import xml.etree.ElementTree as ET

WORKTREE = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get(
    'PIPER_GRIPPER_XACRO',
    '/data/team/users/suhwan/robot-sources/agx_arm_urdf/piper/urdf/piper_with_gripper_description.xacro'))
CANDIDATES = [
    WORKTREE / 'low-level/resources/robots/as2piper',
    WORKTREE / 'low-level/legged_gym/resources/robots/as2piper',
]
ASSET = next((d for d in CANDIDATES if (d / 'urdf/as2piper.urdf').is_file()), None)
if ASSET is None:
    raise SystemExit('Base URDF not found in either known as2piper model directory')
if not SRC.is_file():
    raise SystemExit('Official PiPER xacro not found: ' + str(SRC))

URDF = ASSET / 'urdf/as2piper.urdf'
OUT = ASSET / 'urdf/as2piper_umi_preview.urdf'
UMI = ASSET / 'meshes/umi'
CONFIG = WORKTREE / 'tools/umi_gripper_assembly.json'


def find_user_part(keyword, normalized):
    dst = UMI / normalized
    if dst.is_file():
        return dst
    if not UMI.is_dir():
        raise SystemExit('UMI mesh folder does not exist: ' + str(UMI))
    candidates = [p for p in UMI.iterdir()
                  if p.suffix.lower() == '.stl' and keyword in p.stem.lower()]
    if len(candidates) != 1:
        raise SystemExit('Expected exactly one {} STL in {}, found {}'.format(
            keyword, UMI, [p.name for p in candidates]))
    # Preserve source STL; make a portable ASCII-named copy for URDF renderers.
    shutil.copy2(str(candidates[0]), str(dst))
    print('Named copy: {} -> {}'.format(candidates[0].name, normalized))
    return dst


def stl_bounds(p):
    raw = p.read_bytes()
    # Binary STL stores one normal, three vertices, and attribute bytes / tri.
    if len(raw) >= 84:
        n = struct.unpack_from('<I', raw, 80)[0]
        if 84 + 50 * n == len(raw):
            lo = [math.inf] * 3
            hi = [-math.inf] * 3
            for i in range(n):
                row = struct.unpack_from('<9f', raw, 84 + 50 * i + 12)
                for j in range(0, 9, 3):
                    for k in range(3):
                        v = row[j+k]
                        lo[k] = min(lo[k], v)
                        hi[k] = max(hi[k], v)
            return lo, hi
    # ASCII STL fallback
    vertices = []
    for line in raw.decode('utf-8', errors='replace').splitlines():
        words = line.strip().split()
        if len(words) == 4 and words[0].lower() == 'vertex':
            vertices.append([float(x) for x in words[1:]])
    if not vertices:
        raise SystemExit('STL format or vertices cannot be read: ' + str(p))
    return ([min(v[i] for v in vertices) for i in range(3)],
            [max(v[i] for v in vertices) for i in range(3)])


parts = {
    'pla': find_user_part('pla', 'umi_pla.stl'),
    'tpu': find_user_part('tpu', 'umi_tpu.stl'),
}
bounds = {key: stl_bounds(path) for key, path in parts.items()}

# These are guessed visual assembly offsets, NOT the real physical locations.
# The X direction of the print bed is mapped to local finger -Y.
# Since the two finger link frames are rotated 180 degrees relative to one
# another in the official URDF, copying the same geometry mirrors the pair.
DEFAULT = {
    '_note': ('VISUAL PREVIEW ONLY. Parts have unknown measured assembly transforms; '
              'all offsets below are guesses in each official finger-link frame.'),
    'stl_unit_to_meter': 0.001,
    'print_x_to_finger_minus_y': True,
    'parts': {
        'pla': {'offset_xyz_m': [0.0, 0.0, 0.0],
                'rgba': [0.20, 0.20, 0.22, 1.0]},
        'tpu': {'offset_xyz_m': [0.0, -0.025, 0.0],
                'rgba': [0.08, 0.08, 0.10, 1.0]},
    },
}
if not CONFIG.exists():
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(DEFAULT, indent=2, ensure_ascii=False) + '\n',
                      encoding='utf-8')
    print('Created adjustable preview config:', CONFIG)
config = json.loads(CONFIG.read_text(encoding='utf-8'))
if not config.get('print_x_to_finger_minus_y'):
    raise SystemExit('This builder currently expects print_x_to_finger_minus_y=true')
scale = float(config['stl_unit_to_meter'])
if scale <= 0:
    raise SystemExit('STL scale must be positive')

base = ET.parse(str(URDF)).getroot()
source = ET.parse(str(SRC)).getroot()  # namespaces are handled by XML parser
link_by_name = {el.get('name'): el for el in source.findall('link')}
joint_by_name = {el.get('name'): el for el in source.findall('joint')}
# The upstream gripper xacro may use either the piper or the agx_gripper
# package path, depending on the commit. Both have appeared in official sources.
# Resolve each mesh from the local source tree rather than asserting one prefix.
PACKAGE_PREFIX = 'package://agx_arm_description/agx_arm_urdf/'
PIPER_SRC = SRC.parents[1] / 'meshes'
GRIPPER_SRC = SRC.parents[2] / 'agx_gripper/meshes'


def convert_official_mesh(mesh):
    original = mesh.get('filename', '')
    if not original.startswith(PACKAGE_PREFIX):
        raise SystemExit('Unsupported PiPER mesh URI: ' + original)
    remainder = original[len(PACKAGE_PREFIX):]
    if remainder.startswith('piper/meshes/'):
        subpath = remainder[len('piper/meshes/'):]
        source_candidates = [PIPER_SRC / subpath, GRIPPER_SRC / subpath]
    elif remainder.startswith('agx_gripper/meshes/'):
        subpath = remainder[len('agx_gripper/meshes/'):]
        source_candidates = [GRIPPER_SRC / subpath, PIPER_SRC / subpath]
    else:
        raise SystemExit('Unexpected package mesh directory: ' + original)
    rel = Path(subpath)
    if rel.is_absolute() or '..' in rel.parts:
        raise SystemExit('Unsafe mesh path: ' + original)
    dst = ASSET / 'meshes/piper' / rel
    if not dst.is_file():
        src = next((x for x in source_candidates if x.is_file()), None)
        if src is None:
            raise SystemExit('PiPER mesh not found: {}\nTried: {}'.format(
                original, ', '.join(str(x) for x in source_candidates)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))
        print('Copied official mesh:', src, '->', dst)
    mesh.set('filename', '../meshes/piper/' + rel.as_posix())

new_names = {
    'link6': 'piper_link6',
    'flange_link': 'piper_flange_link',
    'gripper_base': 'piper_gripper_base',
    'gripper_link1': 'piper_gripper_link1',
    'gripper_link2': 'piper_gripper_link2',
}
for required in ('flange_link', 'gripper_base', 'gripper_link1', 'gripper_link2'):
    if required not in link_by_name:
        raise SystemExit('Official source missing link: ' + required)
for required in ('flange_joint', 'gripper_base_joint', 'gripper_joint1', 'gripper_joint2'):
    if required not in joint_by_name:
        raise SystemExit('Official source missing joint: ' + required)

for name in ('flange_link', 'gripper_base', 'gripper_link1', 'gripper_link2'):
    link = deepcopy(link_by_name[name])
    link.set('name', new_names[name])
    # Preserve the stock gripper base and flange. Replace only finger VISUAL
    # geometry; keep official original finger COLLISION/INERTIA in preview.
    if name.startswith('gripper_link'):
        for vis in list(link.findall('visual')):
            link.remove(vis)
        for key in ('pla', 'tpu'):
            low, high = bounds[key]
            # Source STL positions are printer-bed coordinates, in mm. Anchor
            # the part's minimum print X, print Y midpoint and print Z minimum.
            # Rz(-90deg)*(p - anchor) => local -Y points along print +X.
            anchor = [low[0], (low[1] + high[1]) / 2, low[2]]
            # Rz(-90deg)*anchor = [anchor.y, -anchor.x, anchor.z]
            offs = config['parts'][key]['offset_xyz_m']
            if len(offs) != 3:
                raise SystemExit('Expected three offset_xyz_m for ' + key)
            xyz = [float(offs[0]) - scale*anchor[1],
                   float(offs[1]) + scale*anchor[0],
                   float(offs[2]) - scale*anchor[2]]
            vis = ET.SubElement(link, 'visual', name='umi_' + key)
            ET.SubElement(vis, 'origin',
                          xyz=' '.join('{:.9g}'.format(v) for v in xyz),
                          rpy='0 0 -1.57079632679')
            geo = ET.SubElement(vis, 'geometry')
            ET.SubElement(geo, 'mesh', filename='../meshes/umi/' + parts[key].name,
                          scale='{0} {0} {0}'.format(scale))
            material = ET.SubElement(vis, 'material', name='umi_' + key + '_material')
            ET.SubElement(material, 'color',
                          rgba=' '.join(str(v) for v in config['parts'][key]['rgba']))
    # Normalize original flange/base and stock finger collision mesh paths.
    # Custom UMI finger visual meshes already use ../meshes/umi and are left alone.
    for mesh in link.findall('.//mesh'):
        if mesh.get('filename', '').startswith('package://'):
            convert_official_mesh(mesh)
    base.append(link)

for name in ('flange_joint', 'gripper_base_joint', 'gripper_joint1', 'gripper_joint2'):
    j = deepcopy(joint_by_name[name])
    j.set('name', 'piper_' + name)
    for tag in ('parent', 'child'):
        el = j.find(tag)
        if el is None or el.get('link') not in new_names:
            raise SystemExit('Unknown PiPER joint endpoint in ' + name)
        el.set('link', new_names[el.get('link')])
    if name.startswith('gripper_joint'):
        # Static preview: freeze fingers without increasing low-level DOF.
        j.set('type', 'fixed')
        for tag in ('axis', 'limit', 'mimic', 'dynamics', 'safety_controller'):
            node = j.find(tag)
            if node is not None:
                j.remove(node)
    base.append(j)

# No fabricated TCP: real contact geometry must be measured after CAD alignment.

# Structural and asset integrity checks.
all_links = [x.get('name') for x in base.findall('link')]
all_joints = [x.get('name') for x in base.findall('joint')]
if len(all_links) != len(set(all_links)) or len(all_joints) != len(set(all_joints)):
    raise SystemExit('Duplicate link or joint name in output')
link_names = set(all_links)
for j in base.findall('joint'):
    for tag in ('parent', 'child'):
        if j.find(tag).get('link') not in link_names:
            raise SystemExit('Dangling {} link in {}'.format(tag, j.get('name')))
    if j.get('type') in ('revolute', 'continuous', 'prismatic') and \
       j.get('name').startswith('piper_gripper_'):
        raise SystemExit('Unexpected gripper DOF in preview')
actuated = [j.get('name') for j in base.findall('joint')
            if j.get('type') in ('revolute', 'continuous', 'prismatic')]
assert len(actuated) == 18, 'Expected 18 DOFs, got ' + str(len(actuated))
for mesh in base.findall('.//mesh'):
    name = mesh.get('filename')
    if name.startswith('../meshes/') and not (ASSET / 'urdf' / name).resolve().is_file():
        raise SystemExit('Output references missing mesh: ' + name)

ET.ElementTree(base).write(str(OUT), encoding='utf-8', xml_declaration=True)
ET.parse(str(OUT))
print('\nOutput URDF:', OUT)
print('Links:', len(all_links), '| active DOFs:', len(actuated), '(unchanged)')
print('Original PiPER chassis/flange: kept unchanged')
print('Custom UMI visuals: PLA+TPU on each of two fingers (ESTIMATED mounting)')
for key, (lo, hi) in bounds.items():
    print(' {} STL bbox (mm assumed): {}'.format(key, [round(hi[i] - lo[i], 2) for i in range(3)]))
print('Assembly config:', CONFIG)
print('WARNING: stock finger collision/inertia remains; do NOT train or assess ground contact with this preview!')
