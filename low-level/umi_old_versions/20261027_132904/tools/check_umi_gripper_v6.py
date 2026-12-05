#!/usr/bin/env python3
# Python3.8 compatible; read URDF structure first, then load with Isaac Gym CPU PhysX.
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'low-level/resources/robots/as2piper'
URDF = ASSET / 'urdf/as2piper_umi_actuated_v6.urdf'
OPEN = ASSET / 'urdf/as2piper_umi_open_pose_v6.urdf'
REPORT = ROOT / 'tools/umi_v6_fit_report.json'

assert URDF.is_file(), URDF
assert OPEN.is_file(), OPEN
assert REPORT.is_file(), REPORT
r = ET.parse(str(URDF)).getroot()
rv = ET.parse(str(OPEN)).getroot()
dofs = [j.get('name') for j in r.findall('joint')
        if j.get('type') in ('revolute', 'continuous', 'prismatic')]
dofs_view = [j.get('name') for j in rv.findall('joint')
             if j.get('type') in ('revolute', 'continuous', 'prismatic')]
assert len(dofs) == 20, dofs
assert len(dofs_view) == 18, dofs_view
assert dofs[-2:] == ['piper_gripper_joint1', 'piper_gripper_joint2']
for j in (r.find("joint[@name='piper_gripper_joint1']"),
          r.find("joint[@name='piper_gripper_joint2']")):
    assert j is not None and j.get('type') == 'prismatic'
    print(j.get('name'), j.find('limit').attrib)

report = json.loads(REPORT.read_text(encoding='utf-8'))
assert abs(report['full_open_outer_width_mm'] - 130.5) < 0.01
assert report['min_closed_inner_gap_AABB_mm'] >= 2 - 1e-4
print('URDF XML checks OK. Open width = %.2f mm; closed AABB gap = %.2f mm.' % (
    report['full_open_outer_width_mm'], report['min_closed_inner_gap_AABB_mm']))

# IsaacGym MUST be imported before torch inside this process.
from isaacgym import gymapi

gym = gymapi.acquire_gym()
params = gymapi.SimParams()
params.dt = 1.0 / 60.0
params.up_axis = gymapi.UP_AXIS_Z
params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
params.use_gpu_pipeline = False
params.physx.use_gpu = False
sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
assert sim is not None, 'PhysX create_sim failed'
try:
    options = gymapi.AssetOptions()
    options.fix_base_link = False
    options.collapse_fixed_joints = True
    asset = gym.load_asset(sim, str(ASSET), 'urdf/as2piper_umi_actuated_v6.urdf', options)
    assert asset is not None, 'Isaac Gym asset load failed'
    names = list(gym.get_asset_dof_names(asset))
    assert len(names) == 20 and names[-2:] == dofs[-2:], names
    props = gym.get_asset_dof_properties(asset)
    for i in (18, 19):
        print(i, names[i], '[%.5f, %.5f] m' % (props['lower'][i], props['upper'][i]))
    print('ISAAC GYM V6 LOAD: SUCCESS')
finally:
    gym.destroy_sim(sim)
