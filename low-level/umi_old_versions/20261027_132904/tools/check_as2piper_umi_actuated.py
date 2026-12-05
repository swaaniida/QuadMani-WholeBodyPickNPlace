#!/usr/bin/env python3
"""Isaac Gym CPU-PhysX asset smoke test for 20-DOF AS2 + PiPER + UMI."""
from pathlib import Path
from isaacgym import gymapi  # MUST import isaacgym before torch.

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT/'low-level/resources/robots/as2piper'
if not (ASSET/'urdf/as2piper_umi_actuated.urdf').is_file():
    raise SystemExit('Run tools/build_as2piper_umi_actuated.py first')

gym = gymapi.acquire_gym()
p = gymapi.SimParams()
p.dt = 1.0/60.0
p.up_axis = gymapi.UP_AXIS_Z
p.gravity = gymapi.Vec3(0,0,-9.81)
p.use_gpu_pipeline = False
p.physx.use_gpu = False
sim = gym.create_sim(0,-1,gymapi.SIM_PHYSX,p)
if sim is None:
    raise RuntimeError('Cannot create CPU-PhysX simulator')
try:
    opts=gymapi.AssetOptions()
    opts.fix_base_link=False
    opts.collapse_fixed_joints=False
    asset=gym.load_asset(sim,str(ASSET),'urdf/as2piper_umi_actuated.urdf',opts)
    if asset is None:raise RuntimeError('Asset loading failed; inspect preceding warnings')
    names=list(gym.get_asset_dof_names(asset))
    bodies=list(gym.get_asset_rigid_body_names(asset))
    props=gym.get_asset_dof_properties(asset)
    print('DOF COUNT:',len(names),'| BODY COUNT:',len(bodies))
    for i,n in enumerate(names):
        print('{:2d}: {:28s} [{:+.5f}, {:+.5f}]'.format(
              i,n,props['lower'][i],props['upper'][i]))
    assert len(names)==20, 'Expected 18 WBC + 2 gripper prismatic DOFs'
    assert names[-2:]==['piper_gripper_joint1','piper_gripper_joint2'],names[-2:]
    for n in ('piper_gripper_base','piper_gripper_link1','piper_gripper_link2','piper_umi_nominal_tcp'):
        assert n in bodies,n
    assert props['lower'][-2]<=.05<=props['upper'][-2]
    assert props['lower'][-1]<=-.05<=props['upper'][-1]
    print('ISAAC GYM 20-DOF LOAD: SUCCESS')
    print('Reminder: visual open_pose_preview is STATIC; actuated URDF needs OPEN POSITION CONTROL.')
finally:
    gym.destroy_sim(sim)
