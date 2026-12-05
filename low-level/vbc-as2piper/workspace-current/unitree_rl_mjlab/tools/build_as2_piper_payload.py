"""Generate fixed PiPER+UMI inertia and an Orin64 body for the official AS2 MJCF."""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


REPO = Path(__file__).resolve().parents[1]
V7_URDF = REPO.parent / "low-level-as2piper-hw/resources/robots/as2piper/urdf/as2piper_head_umi_orin64_backmount.urdf"
AS2_XML = REPO / "src/assets/robots/unitree_as2/xmls/as2.xml"
OUT_XML = REPO / "src/assets/robots/unitree_as2/xmls/as2_piper_head.xml"
OUT_JSON = REPO / "src/assets/robots/unitree_as2/xmls/as2_piper_head_payload.json"
MOUNT_XYZ = (0.22435, 0.0, 0.1319)


def transform(xyz: str | None, rpy: str | None) -> np.ndarray:
  pos = np.fromstring(xyz or "0 0 0", sep=" ")
  angles = np.fromstring(rpy or "0 0 0", sep=" ")
  result = np.eye(4)
  result[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
  result[:3, 3] = pos
  return result


def aggregate(q: dict[str, float]) -> tuple[float, np.ndarray, np.ndarray]:
  root = ET.parse(V7_URDF).getroot()
  links = {item.get("name"): item for item in root.findall("link")}
  children: dict[str, list[ET.Element]] = {}
  for joint in root.findall("joint"):
    children.setdefault(joint.find("parent").get("link"), []).append(joint)

  transforms = {"piper_base_link": np.eye(4)}
  stack = ["piper_base_link"]
  while stack:
    parent = stack.pop()
    for joint in children.get(parent, []):
      child = joint.find("child").get("link")
      if child not in links:
        continue
      joint_tf = transform(
        joint.find("origin").get("xyz") if joint.find("origin") is not None else None,
        joint.find("origin").get("rpy") if joint.find("origin") is not None else None,
      )
      value = q.get(joint.get("name"), 0.0)
      axis = joint.find("axis")
      if joint.get("type") in ("revolute", "continuous"):
        vector = np.fromstring(axis.get("xyz", "0 0 1"), sep=" ")
        rotation = np.eye(4)
        rotation[:3, :3] = Rotation.from_rotvec(vector * value).as_matrix()
        joint_tf = joint_tf @ rotation
      elif joint.get("type") == "prismatic":
        vector = np.fromstring(axis.get("xyz", "0 0 1"), sep=" ")
        joint_tf[:3, 3] += joint_tf[:3, :3] @ (vector * value)
      transforms[child] = transforms[parent] @ joint_tf
      stack.append(child)

  parts = []
  total_mass = 0.0
  weighted_com = np.zeros(3)
  for name, link in links.items():
    if name not in transforms:
      continue
    inertial = link.find("inertial")
    if inertial is None:
      continue
    mass = float(inertial.find("mass").get("value"))
    io = inertial.find("origin")
    tf = transforms[name] @ transform(
      io.get("xyz") if io is not None else None,
      io.get("rpy") if io is not None else None,
    )
    attrs = inertial.find("inertia").attrib
    inertia = np.array([
      [float(attrs["ixx"]), float(attrs.get("ixy", 0)), float(attrs.get("ixz", 0))],
      [float(attrs.get("ixy", 0)), float(attrs["iyy"]), float(attrs.get("iyz", 0))],
      [float(attrs.get("ixz", 0)), float(attrs.get("iyz", 0)), float(attrs["izz"])],
    ])
    inertia = tf[:3, :3] @ inertia @ tf[:3, :3].T
    com = tf[:3, 3]
    parts.append((mass, com, inertia))
    total_mass += mass
    weighted_com += mass * com

  com = weighted_com / total_mass
  inertia_com = np.zeros((3, 3))
  for mass, part_com, inertia in parts:
    delta = part_com - com
    inertia_com += inertia + mass * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
  return total_mass, com, inertia_com


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--joint2", type=float, default=0.0)
  parser.add_argument("--joint3", type=float, default=0.0)
  parser.add_argument("--joint5", type=float, default=0.0)
  args = parser.parse_args()
  if not V7_URDF.is_file():
    raise FileNotFoundError(f"V7 URDF not found: {V7_URDF}")

  pose = {
    "piper_joint2": args.joint2,
    "piper_joint3": args.joint3,
    "piper_joint5": args.joint5,
    "piper_gripper_joint1": 0.05,
    "piper_gripper_joint2": -0.05,
  }
  mass, com, inertia = aggregate(pose)
  robot = ET.parse(V7_URDF).getroot()
  mount = robot.find("./joint[@name='as2_to_piper']/origin")
  if not np.allclose(np.fromstring(mount.get('xyz'), sep=' '), MOUNT_XYZ):
    raise RuntimeError("Head mount origin differs from configured MOUNT_XYZ")
  if not np.allclose(np.fromstring(mount.get('rpy', '0 0 0'), sep=' '), 0):
    raise RuntimeError("Expected identity head mount rotation")
  orin_link = robot.find("./link[@name='jetson_agx_orin64_link']")
  orin_joint = robot.find("./joint[@name='jetson_agx_orin64_fixed']")
  if orin_link is None or orin_joint is None or orin_joint.find('parent').get('link') != 'base_link':
    raise RuntimeError("Expected Orin64 fixed directly to AS2 base_link")
  orin_origin = orin_joint.find('origin')
  orin_mass = float(orin_link.find('inertial/mass').get('value'))
  orin_inertial = orin_link.find('inertial')
  orin_tf = transform(orin_inertial.find('origin').get('xyz'), orin_inertial.find('origin').get('rpy'))
  a = orin_inertial.find('inertia').attrib
  orin_inertia = np.array([[float(a['ixx']), float(a['ixy']), float(a['ixz'])],
                           [float(a['ixy']), float(a['iyy']), float(a['iyz'])],
                           [float(a['ixz']), float(a['iyz']), float(a['izz'])]])
  orin_inertia = orin_tf[:3, :3] @ orin_inertia @ orin_tf[:3, :3].T
  def numbers(values):
    return ' '.join(f'{v:.12g}' for v in values)
  def quat(rpy):
    xyzw = Rotation.from_euler('xyz', np.fromstring(rpy or '0 0 0', sep=' ')).as_quat()
    return numbers(xyzw[[3, 0, 1, 2]])
  orin_body = ET.Element('body', name='jetson_agx_orin64_link',
                         pos=orin_origin.get('xyz'), quat=quat(orin_origin.get('rpy')))
  ET.SubElement(orin_body, 'inertial', mass=str(orin_mass), pos=numbers(orin_tf[:3, 3]),
                fullinertia=numbers([orin_inertia[0, 0], orin_inertia[1, 1], orin_inertia[2, 2],
                                     orin_inertia[0, 1], orin_inertia[0, 2], orin_inertia[1, 2]]))
  for kind in ('visual', 'collision'):
    element = orin_link.find(kind)
    origin = element.find('origin')
    half_size = np.fromstring(element.find('geometry/box').get('size'), sep=' ') / 2
    geom = ET.SubElement(orin_body, 'geom', {
      'name': f'orin64_{kind}', 'class': kind, 'type': 'box', 'size': numbers(half_size),
      'pos': origin.get('xyz', '0 0 0'), 'quat': quat(origin.get('rpy')),
      'rgba': '0.22 0.24 0.26 1',
    })
  result = {
    "source_urdf": str(V7_URDF),
    "source_mount_joint": "as2_to_piper",
    "mount_xyz_m": MOUNT_XYZ,
    "fixed_arm_joint_pose_rad": pose,
    "mass_kg": mass,
    "com_in_piper_base_m": com.tolist(),
    "inertia_about_com_kg_m2": inertia.tolist(),
    "orin64": {
      "mass_kg": orin_mass, "origin_in_as2_base_m": orin_origin.get('xyz'),
      "inertia_about_com_kg_m2": orin_inertia.tolist(),
    },
    "total_added_mass_kg": mass + orin_mass,
  }

  source = AS2_XML.read_text()
  if "fixed_head_piper_payload" in source:
    start = source.index('      <body name="fixed_head_piper_payload"')
    end = source.index("      </body>", start) + len("      </body>\n")
    source = source[:start] + source[end:]
  insertion = source.rfind("    </body>")
  if insertion < 0:
    raise RuntimeError("Official AS2 root body closing tag was not found")
  body_xml = (
    f'      <body name="fixed_head_piper_payload" pos="{" ".join(f"{v:.8f}" for v in MOUNT_XYZ)}">\n'
    f'        <inertial pos="{" ".join(f"{v:.9f}" for v in com)}" mass="{mass:.9f}" '
    f'fullinertia="{" ".join(f"{v:.12g}" for v in (inertia[0, 0], inertia[1, 1], inertia[2, 2], inertia[0, 1], inertia[0, 2], inertia[1, 2]))}" />\n'
    "      </body>\n"
  )
  body_xml += '      ' + ET.tostring(orin_body, encoding='unicode') + '\n'
  OUT_XML.write_text(source[:insertion] + body_xml + source[insertion:])
  OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")

  model = mujoco.MjModel.from_xml_path(str(OUT_XML))
  base_model = mujoco.MjModel.from_xml_path(str(AS2_XML))
  added_mass = model.body_mass.sum() - base_model.body_mass.sum()
  if not np.isclose(added_mass, mass + orin_mass, atol=1e-8):
    raise RuntimeError(f"Added model mass mismatch: {added_mass}")
  if model.nv != 18 or model.nu != 0:
    raise RuntimeError(f"Unexpected augmented AS2 model dimensions: nv={model.nv}, nu={model.nu}")
  print(json.dumps({**result, "mjcf_nq": model.nq, "mjcf_nv": model.nv, "mjcf_nu": model.nu}, indent=2))


if __name__ == "__main__":
  main()
