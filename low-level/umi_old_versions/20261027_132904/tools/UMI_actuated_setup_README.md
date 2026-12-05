# AS2 + PiPER + UMI, actuated gripper

These scripts are for the user's `vbc-as2piper` worktree, not `vbc-legacy`.

## Files to put in `vbc-as2piper/tools/`
- `build_as2piper_umi_actuated.py`: generates `as2piper_umi_actuated.urdf` with 20 movable joints, plus `as2piper_umi_open_pose_preview.urdf` (static open view only).
- `check_as2piper_umi_actuated.py`: Isaac Gym CPU-PhysX smoke test.
- `umi_gripper_hold_open.py`: minimal per-actor PID drive setup for demonstration; not the complete VBC RL integration.

## Required existing source files
- `low-level/resources/robots/as2piper/urdf/as2piper.urdf`
- `low-level/resources/robots/as2piper/meshes/umi/umi_pla.stl`
- `low-level/resources/robots/as2piper/meshes/umi/umi_tpu.stl`
- `/data/team/users/suhwan/robot-sources/agx_arm_urdf/piper/urdf/piper_with_gripper_description.xacro`

Run:
```bash
cd /data/team/users/suhwan/vbc-as2piper
python -u tools/build_as2piper_umi_actuated.py
python -u tools/check_as2piper_umi_actuated.py
```

To visualize fully open fingers in VS Code, preview the **static** `.../urdf/as2piper_umi_open_pose_preview.urdf`. For simulation use **only** `.../urdf/as2piper_umi_actuated.urdf`.

## Mechanical assembly, CAD-derived only from STL shapes
- PLA exported printer X width 33.02 mm; printer Y width 37 mm with U-slot ~22 mm; printer Z bracket depth 33.5 mm.
- TPU exported printer X long axis 110.35 mm, printer Y width 33.02 mm, printer Z thickness 22 mm.
- Rotate PLA to align +print Z with the forward finger-tip direction; rotate TPU to align +print X with that same direction, +print Z with the PLA U-slot thickness.
- TPU starts 8 mm from the PLA mounting plane; the TPU overlaps the U-slot and extends out beyond the bracket.
- These placements are *shape-aligned estimates*; bolt-hole attachment coordinate, insertion depth and actual mass are not proven by the separate STL files.

## Actuation details
Simulation DOF order is verified by `check_*`: first 12 AS2, next 6 PiPER arm, last 2 finger joints.
- `piper_gripper_joint1`: prismatic, open `+0.05m`
- `piper_gripper_joint2`: prismatic, open `-0.05m`
- The physical PiPER mechanism has a **single coupled gripper actuator**; in Isaac Gym, synchronize the two sliders using one commanded opening. The original Xacro's virtual gripper/mimic driver is not duplicated, to avoid an unactuated third DOF.
- WBC output remains 18-D, but the actor has 20 DOFs. Existing low-level state/action/torque, height sampling, reward, default poses, and observation code need to be updated to ensure appropriate 20-DOF actor handling while keeping 18 policy actions.
- A two-finger position target is NOT automatically maintained by the URDF: apply open targets at reset and simulation control steps.

## MUST VERIFY before training/contact tests
1. PLA backplate aligns with true finger carriage and hole pattern; adjust `tools/umi_gripper_actuated.json` offset.
2. Correct global wrist orientation in a real crouch/grasp pose, not the all-zero robot pose.
3. Measured printed masses, self-collision, base-to-arm clearance, and gripper-pad/ground contact.
4. Official PiPER chassis cross width ~142.5 mm as specified by user; DO NOT use this as the flange-to-fingertip reach.
5. Crouch contact must use actual TCP and physics collision geometry, not just an STL bounding box.
