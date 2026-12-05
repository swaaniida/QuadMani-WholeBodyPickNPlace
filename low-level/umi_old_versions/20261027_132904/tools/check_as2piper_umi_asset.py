#!/usr/bin/env python3
"""CPU PhysX smoke test for the AS2+PiPER+UMI VISUAL PREVIEW URDF."""
from pathlib import Path
from isaacgym import gymapi  # Import BEFORE torch

ROOT = Path(__file__).resolve().parents[1]
choices = [
    ROOT / 'low-level/legged_gym/resources/robots/as2piper',
    ROOT / 'low-level/resources/robots/as2piper',
]
ASSET = next((x for x in choices if (x / 'urdf/as2piper_umi_preview.urdf').exists()), None)
if ASSET is None:
    raise SystemExit('Missing preview URDF; run tools/build_as2piper_umi_preview.py first')

gym = gymapi.acquire_gym()
params = gymapi.SimParams()
params.dt = 1.0 / 60.0
params.up_axis = gymapi.UP_AXIS_Z
params.gravity = gymapi.Vec3(0, 0, -9.81)
params.use_gpu_pipeline = False
params.physx.use_gpu = False
sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
if sim is None:
    raise RuntimeError('Isaac Gym failed to create CPU PhysX simulation')
try:
    opts = gymapi.AssetOptions()
    opts.fix_base_link = False
    opts.collapse_fixed_joints = False  # Show all new gripper links by name
    asset = gym.load_asset(sim, str(ASSET), 'urdf/as2piper_umi_preview.urdf', opts)
    if asset is None:
        raise RuntimeError('Isaac Gym failed to load AS2+PiPER+UMI preview asset')
    dofs = list(gym.get_asset_dof_names(asset))
    bodies = list(gym.get_asset_rigid_body_names(asset))
    print('\nDOF COUNT:', len(dofs))
    print('BODY COUNT:', len(bodies))
    print('Finger links:', [s for s in bodies if 'gripper' in s or 'flange' in s])
    assert len(dofs) == 18, 'This preview must preserve 18 actuated joints'
    for n in ('piper_flange_link', 'piper_gripper_base',
              'piper_gripper_link1', 'piper_gripper_link2'):
        assert n in bodies, 'Missing rigid body: ' + n
    print('ISAAC GYM PREVIEW LOAD: SUCCESS')
    print('NOTICE: stock PiPER finger collision and inertia, not custom UMI physics.')
finally:
    gym.destroy_sim(sim)
