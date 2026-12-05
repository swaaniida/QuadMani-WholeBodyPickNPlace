# AS2 + PiPER + UMI + Orin64 browser GUI

The GUI uses mjlab Viser and client-side WebGL. Server EGL, X11, and GPU rendering are not required. The no-checkpoint preview uses native MuJoCo CPU kinematics only and does not run a walking controller. Policy evaluation uses the existing local training environment and defaults to one CUDA environment.

## Connect

On the server:

```bash
cd /data/team/users/suhwan/vbc-as2piper/unitree_rl_mjlab
bash scripts/gui_as2.sh --mode preview --port 8090
```

On the local PC, open an SSH tunnel (use the same SSH host/alias used to reach this server):

```bash
ssh -N -L 8090:127.0.0.1:8090 -L 8091:127.0.0.1:8091 vbc@astrago
```

Open `http://127.0.0.1:8090` in the local PC browser. Drag to orbit and scroll to zoom. `Preview body yaw` changes the static pose; `Reset preview pose` resets it. If an existing preview already occupies port 8090, connect to it or choose a different port.

## Evaluate a checkpoint

After training, in another server terminal:

```bash
cd /data/team/users/suhwan/vbc-as2piper/unitree_rl_mjlab
bash scripts/gui_as2.sh --mode policy --checkpoint latest --terrain flat --port 8091
```

Open `http://127.0.0.1:8091`. The evaluation starts paused, with manual command control enabled and all velocity commands zero. Click **Play**, then adjust **Controls → Commands → Twist** (`lin_vel_x`, `lin_vel_y`, `ang_vel_z`). `Zero` clears the velocity command, and `Reset Environment` resets the robot.

`latest` selects the newest run containing a checkpoint under `logs/rsl_rl/as2_piper_head_orin64_velocity`, then its highest-numbered `model_*.pt`. The selected full path is printed. To reproduce an evaluation, specify that exact path instead of `latest`:

```bash
bash scripts/gui_as2.sh --mode policy --checkpoint /absolute/path/to/model_10000.pt --terrain flat --port 8091
```

`--terrain` accepts `flat`, `rough`, `slope`, and `stairs`. Restart the evaluation with the desired option. Non-flat test terrains use a fixed seed 42, one 8x8 m patch, and difficulty 0.2. All options retain the flat-trained observation layout, actions, and robot physics; no terrain scan is added to the actor. Non-flat performance is an evaluation result, not a training guarantee. GPU evaluation should be started after training completes to avoid sharing its compute resources. `--device cpu` is available but can run below real time.

## Model and validation

The preview and evaluation add 13 PiPER/UMI visual meshes from the same source URDF and fixed arm pose as the training payload metadata. They are visual-only, have zero mass, and do not add collisions. Training XML and training task configurations are not modified. Orin uses the existing training box geometry. Robot total mass remains 23.328064 kg; raw robot nq/nv remain 19/18, and the assembled controlled scene has 12 actuators. Mass, principal inertia, inertial frames, and DOFs are checked when adding visuals.

Verification artifacts are under `reports/gui_setup/`: browser screenshots, browser interaction results, and compilation results for all four terrains. A separate `.gui-tools` environment and project-local Chromium libraries/fonts are used for browser checks; no system packages were installed and no training dependencies were reinstalled.

With the preview server running, repeat the browser check on this server with:

```bash
bash scripts/check_gui_as2.sh
```

The browser check uses software WebGL, verifies a visible canvas, changes the robot yaw, checks a server round-trip through Reset, exercises orbit/zoom, and saves screenshots. The test browser can display a software-rendering notice; a local PC with browser hardware acceleration uses its own GPU.

Validated on 2026-11-10: no-checkpoint CPU preview loaded all 13 added visuals; real Chromium WebGL canvas displayed the robot; yaw changed 0 to 30 degrees and reset to 0 through the server callback; orbit and zoom screenshots saved; page_errors was empty. Flat/rough/slope/stairs each compiled with nq=19, nv=18, nu=12. Policy execution is prepared but was not run during the active training job.

Stability evaluation on 2026-11-10 found persistent CCD convergence warnings on generated rough/slope heightfields, even with the official rough contact budget. Those terrain outcomes are diagnostic and are not validated stability evidence; see reports/stability_headpiper_orin64_model10000_20261110/REPORT.md. Flat evaluation has no such warning.
