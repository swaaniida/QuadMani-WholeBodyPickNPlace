"""Evaluation-only visual meshes; leave training physics and files unchanged."""

from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / 'src/assets/robots/unitree_as2/xmls/as2_piper_head.xml'
META = XML.with_name('as2_piper_head_payload.json')


def tf(element):
  t = np.eye(4)
  if element is not None:
    t[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
  return t


def visual_spec():
  meta = json.loads(META.read_text())
  urdf = Path(meta['source_urdf'])
  robot = ET.parse(urdf).getroot()
  # Upstream XML has one missing inter-attribute space accepted by MuJoCo.
  tree = ET.fromstring(re.sub(r'"(?=[A-Za-z_][\w]*=)', '" ', XML.read_text()))
  tree.find('compiler').set('meshdir', str(XML.parent / 'assets'))
  assets = tree.find('asset')
  payload = tree.find("./worldbody/body[@name='base_link']/body[@name='fixed_head_piper_payload']")
  links = {x.get('name'): x for x in robot.findall('link')}
  children = {}
  for j in robot.findall('joint'):
    children.setdefault(j.find('parent').get('link'), []).append(j)
  transforms = {'piper_base_link': np.eye(4)}
  todo = ['piper_base_link']
  pose = meta['fixed_arm_joint_pose_rad']
  while todo:
    parent = todo.pop()
    for joint in children.get(parent, []):
      child = joint.find('child').get('link')
      t = tf(joint.find('origin'))
      q = pose.get(joint.get('name'), 0.0)
      if joint.get('type') in ('revolute', 'continuous', 'prismatic'):
        axis = np.fromstring(joint.find('axis').get('xyz', '0 0 1'), sep=' ')
        motion = np.eye(4)
        if joint.get('type') == 'prismatic':
          motion[:3, 3] = axis * q
        else:
          motion[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
        t = t @ motion
      transforms[child] = transforms[parent] @ t
      todo.append(child)
  count = 0
  for name, link_tf in transforms.items():
    for visual in links[name].findall('visual'):
      mesh = visual.find('geometry/mesh')
      if mesh is None:
        raise ValueError(f'Unsupported visual on {name}')
      path = (urdf.parent / mesh.get('filename')).resolve()
      if path.suffix.lower() == '.dae':
        path = path.parent.parent / (path.stem + '.stl')
      if not path.is_file():
        raise FileNotFoundError(path)
      key = f'gui_piper_mesh_{count}'
      ET.SubElement(assets, 'mesh', name=key, file=str(path), scale=mesh.get('scale', '1 1 1'))
      t = link_tf @ tf(visual.find('origin'))
      xyzw = Rotation.from_matrix(t[:3, :3]).as_quat()
      color = visual.find('material/color')
      rgba = color.get('rgba') if color is not None else '0.22 0.26 0.30 1'
      ET.SubElement(payload, 'geom', {
        'name': key, 'type': 'mesh', 'mesh': key, 'class': 'visual',
        'pos': ' '.join(map(str, t[:3, 3])),
        'quat': ' '.join(map(str, xyzw[[3, 0, 1, 2]])),
        'rgba': rgba, 'mass': '0', 'contype': '0', 'conaffinity': '0', 'group': '2',
      })
      count += 1
  cache = ROOT / '.cache/gui'
  cache.mkdir(parents=True, exist_ok=True)
  target = cache / 'as2_piper_orin_visual.xml'
  temp = target.with_suffix('.tmp')
  temp.write_text(ET.tostring(tree, encoding='unicode'))
  temp.replace(target)
  spec = mujoco.MjSpec.from_file(str(target))
  before = mujoco.MjModel.from_xml_path(str(XML))
  after = spec.compile()
  if before.nq != after.nq or before.nv != after.nv or not np.isclose(before.body_mass.sum(), after.body_mass.sum(), atol=1e-9):
    raise RuntimeError('GUI visual geometry changed training mass or DOFs')
  for field in ('body_mass', 'body_inertia', 'body_ipos', 'body_iquat'):
    if not np.allclose(getattr(before, field), getattr(after, field), atol=1e-9):
      raise RuntimeError(f'GUI visual geometry changed {field}')
  print(f'[GUI] Added {count} visual meshes; mass={after.body_mass.sum():.6f} kg, nq={after.nq}, nv={after.nv}', flush=True)
  return spec
