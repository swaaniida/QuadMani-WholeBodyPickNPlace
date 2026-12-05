# AS2 official velocity training setup

## Tasks

- `Unitree-As2-Flat` / `Unitree-As2-Rough`: upstream Unitree AS2 tasks, unchanged.
- `Unitree-As2-PiperHead-Flat` / `Unitree-As2-PiperHead-Rough`: same AS2 task configuration, with the V7 PiPER+UMI assembly represented as a fixed inertial payload at the head mount and the Orin64 box fixed to the back.

The payload is derived from `low-level-as2piper-hw/resources/robots/as2piper/urdf/as2piper_head_umi_orin64_backmount.urdf`, using mount transform `(0.22435, 0, 0.1319) m`, arm joints at zero except the gripper held open (`+0.05/-0.05 m`). The generated assembly mass is 4.815564 kg. Its inertial tensor is aggregated from the V7 link inertias with the parallel-axis theorem. It has no added arm actions or reward terms; the policy still outputs 12 AS2 leg actions. PiPER has no visual/collision meshes in this inertial representation. Orin64 includes its URDF box visual, collision, mass (0.8725 kg), and inertia at AS2 base position (-0.03, 0, 0.111875) m. The box size is 0.11 x 0.11 x 0.07165 m. Total added PiPER+UMI+Orin mass is 5.688064 kg. The model is intended for locomotion stability comparison, not arm collision or manipulation evaluation.

To regenerate the payload after changing the V7 URDF or chosen joint pose:

```bash
cd /data/team/users/suhwan/vbc-as2piper/unitree_rl_mjlab
.venv/bin/python tools/build_as2_piper_payload.py
```

## Run

The default upstream AS2 PPO config uses 10,001 iterations. Example runs:

```bash
scripts/train_as2.sh Unitree-As2-Flat --env.scene.num-envs=4096 --agent.max-iterations=10001
scripts/train_as2.sh Unitree-As2-PiperHead-Flat --env.scene.num-envs=4096 --agent.max-iterations=10001
```

The launcher defaults to W&B online logging through API endpoint `https://api.forge.coreweave.com` (browser UI: `https://forge.coreweave.com/wandb`), project `as2piper-unitree-gait` for both variants. Explicit `WANDB_MODE`, `WANDB_BASE_URL`, and `--agent.wandb-project` settings override these defaults. Authentication and successful online upload have not been checked; no long training was started. Orin64 is included in this payload model; output directory is `as2_piper_head_orin64_velocity`.

## Environment compatibility notes

The server is Ubuntu 20.04 / Python 3.8 by default, NVIDIA driver 535.161.08 (CUDA driver API 12.2), A100 MIG 3g.40GB. A project-local CPython 3.11.18 environment is used because mjlab requires Python 3.10 or newer. The local dependency pins are MuJoCo 3.5.0, MuJoCo-Warp 3.6.0, Warp 1.19.0 CUDA-12 wheel, PyTorch 2.7.1+cu118, and W&B 0.23.0.

The 12.2 driver cannot use conditional CUDA graph nodes, so CUDA graph capture is disabled and ordinary GPU simulation is used. `scripts/apply_mjlab_cuda_compat.py` applies compatibility fixes for mjlab's Warp driver-version accessor and MuJoCo-Warp's unreachable UNKNOWN sensor-frame branch. A CUDA GPU smoke run completed one PPO update (2 environments, 48 simulation steps). It validates model construction, GPU simulation, contacts/sensors, and PPO logging, but does not validate convergence or production throughput.

The PiPER+UMI task differs from upstream in the added PiPER+UMI payload inertia and Orin64 body, task ID, W&B project label, and separate output directory. Upstream AS2 reward terms, observations, commands, reset behavior, gait settings, randomization, and PPO hyperparameters remain inherited from the official AS2 task.

API endpoint correction: unauthenticated GraphQL POST to the browser URL returned HTTP 405; the direct API host returned HTTP 200. Login must target the API host. Authenticated upload still requires verification after login.
