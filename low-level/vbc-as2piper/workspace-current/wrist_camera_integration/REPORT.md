# D435i wrist-camera integration

Applied in place to **47 active PiPER-family URDFs across nine robot asset
packs**. Existing AS2/PiPER/UMI geometry, link parameters, active joints and
controller code are preserved. Exact-byte backups precede the changes.

Historical `audit/before`, experiments, vendor models and B1/Z1 assets were
excluded. These are historical or mechanically incompatible with the PiPER
mount, rather than active PiPER variants.

## Assets and frames

Each asset pack now contains `meshes/wrist_d435i/` and `wrist_camera/`.
The configuration folder includes source geometry/provenance, payload
assumptions and `<urdf-stem>_camera.json` with per-model transforms.

```
piper_flange_link
  -> piper_wrist_camera_mount
    -> wrist_d435i_bottom_screw_frame
      -> wrist_d435i_link
        -> depth/color/IR/accelerometer/gyro frames
```

The RGB frame is `wrist_d435i_color_optical_frame`: X right, Y down, Z forward.
`T_color_tcp` maps existing TCP-frame coordinates into RGB optical coordinates;
`T_tcp_color` is its inverse. All 40 existing nominal TCP frames are retained.
Seven arm-only models originally had no flange/gripper/TCP: the flange required
to support the camera mount was added, but no UMI TCP was invented.

The geometry comes from the verified nominal D435i/PiPER/UMI rig. The camera is
on the selected flange +X side, with the selected 0-degree camera roll. Symmetric
bolt patterns do not prove the hardware clocking. This remains a CAD nominal
assembly, not physical hand-eye/TCP calibration.

Actual intrinsics, distortion and depth scale are device/profile dependent.
No fabricated intrinsic matrix was put into the URDF/configuration. Read them
from the actual RealSense SDK when the device is available.

## Simulation payload assumptions

- Camera mass: official nominal **0.072 kg**, not a hardware measurement.
- The official description labels its original inertia unreliable. The imported
  camera payload uses a uniform bounding-box inertia estimate instead.
- Mount: provisional solid-PLA density **1240 kg/m³** yields
  **0.030276392803 kg**. Actual infill, fasteners and printed mass are unknown.
- Coordinate-only helper links have explicitly zero mass/inertia and fixed
  joints. Existing robot inertias remain unchanged.
- The camera collision box is centered on the actual visual CAD bounds rather
  than the approximate upstream collision-box offset.
- MuJoCo measured added mass is **0.102276392803 kg**, or **0.142276392803 kg**
  where the previously absent 0.04 kg flange was additionally required.

These inertias/masses are documented provisional simulation values.

## Validation

- **47/47** graph, asset-path and camera-transform checks passed.
- **47/47** before/after MuJoCo **3.1.6** imports passed, with no new or
  pre-existing import failures in these checks.
- Runtime joint names/order, `nq` and `nv` remain unchanged. Each source retains
  its original **18 or 20 active joints**.
- **395** original mesh/history/legacy file fingerprints are unchanged.
- **6 regression tests** cover preserved bytes/parameters, idempotent sync,
  comment-stripping generators, TCP handling and payload inertia consistency.
- Static CPU renders show full robot and wrist close-up front/side/top views in
  `renders/`. They do not validate locomotion or physical stability.
- No services or training processes were restarted. Existing cached MJCF XMLs,
  checkpoints, recordings and controller/action-dimension code were untouched.

Full per-model results: `integration_report.json`, `verification_mujoco.json`.

## Check / reapply after generating new URDFs

```bash
cd /data/team/users/suhwan/vbc-as2piper
python tools/sync_wrist_camera.py --check
python tools/sync_wrist_camera.py --apply
PYTHONPATH="$PWD/mujoco_mount_compare/.deps:$PWD/tools" python tools/check_wrist_camera.py --mujoco
```

## Restore original files

The initial exact-byte backup and per-file unified diffs are under:

```
wrist_camera_integration/backups/20261114T123254_841632Z/
  manifest.json
  urdfs/
  diffs/
```

```bash
python tools/sync_wrist_camera.py --restore wrist_camera_integration/backups/20261114T123254_841632Z/manifest.json
```

Restoring recovers the exact original URDF bytes. Added mesh/config assets remain
on disk but become unreferenced.

## Git / provenance

These asset trees were already untracked in the linked worktree before this
change. Ordinary `git diff --stat` therefore does not list these URDF edits.
Actual before/after unified diffs are in the backup's `diffs/` directory.
No git index or legacy worktree content was changed.

`source_bundle/` is self-contained: nominal assembled URDF, full/display meshes,
geometry residuals, payload assumptions and official RealSense license/commit.
It does not require a symlink to the GraspGenX project. Original robot meshes
were not fused, rotated or overwritten; separate camera/mount meshes preserve
each robot's kinematic structure.

## Applied URDF counts

| Tree | Count |
| --- | ---: |
| low-level | 8 |
| low-level-as2piper | 7 |
| low-level-as2piper-forward | 8 |
| low-level-as2piper-gait | 8 |
| low-level-as2piper-head-orin | 4 |
| low-level-as2piper-head-orin-nocontact | 3 |
| low-level-as2piper-hw | 9 |

Runtime camera visuals use the existing 0.35 mm display LOD for simulator compatibility/performance; full-resolution source meshes remain in `source_bundle/meshes/`. Bolt registration and optical-frame placement are derived from full-resolution source geometry.


## Upper wrist correction

Camera and mount were rotated together 180 degrees about flange Z to the upper (-X) side, selecting radial bores 225/135 degrees. The camera-to-mount transform, original gripper/TCP, meshes and actuated joints are unchanged. Transform and per-model camera/TCP metadata were regenerated for all 50 currently active URDFs (including three newer deployment assets). Before-correction source/preview/report are in `before_upper_mount/`; exact URDF backups are identified by the current integration_report.json backup_manifest. The previous lower (+X) clocking is superseded. This is a CAD nominal assembly, not measured hand-eye calibration.

Correction validation: 50 active URDFs load in MuJoCo 3.1.6 with unchanged joint order/nq/nv; six robot sync tests and six camera rig tests pass. Camera-to-mount matrix unchanged exactly; upper bore axes were independently refit at 225/135 degrees. Original 395 protected files remain unchanged.
