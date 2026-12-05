"""CPU static browser preview, or trained-policy evaluation using mjlab Viser."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import time

import mujoco
import numpy as np
import viser

from as2_gui_assets import ROOT, visual_spec


def environment(terrain, robot='loaded'):
  if robot == 'as2':
    from src.tasks.velocity.config.as2.env_cfgs import unitree_as2_flat_env_cfg
    cfg = unitree_as2_flat_env_cfg(play=True)
  else:
    from src.tasks.velocity.config.as2_piper_head.env_cfgs import unitree_as2_piper_head_flat_env_cfg
    cfg = unitree_as2_piper_head_flat_env_cfg(play=True)
  cfg.scene.num_envs = 1
  if robot == 'loaded':
    cfg.scene.entities['robot'].spec_fn = visual_spec
  if terrain != 'flat':
    # Match the official rough task's contact solver budget while retaining
    # the flat policy's observation schema.
    cfg.sim.mujoco.ccd_iterations = 500
    cfg.sim.contact_sensor_maxmatch = 500
    cfg.sim.njmax = 1500
    cfg.sim.nconmax = None
    from mjlab.terrains.config import ROUGH_TERRAINS_CFG
    gen = deepcopy(ROUGH_TERRAINS_CFG)
    key = {'rough': 'random_rough', 'slope': 'hf_pyramid_slope', 'stairs': 'pyramid_stairs'}[terrain]
    gen.sub_terrains = {key: gen.sub_terrains[key]}
    gen.sub_terrains[key].proportion = 1.0
    gen.num_rows = gen.num_cols = 1
    gen.border_width = 4.0
    gen.curriculum = False
    gen.seed = 42
    gen.difficulty_range = (0.2, 0.2)
    cfg.scene.terrain.terrain_type = 'generator'
    cfg.scene.terrain.terrain_generator = gen
    cfg.scene.terrain.max_init_terrain_level = 0
  # Keep the flat-trained 47D actor observations on every evaluation terrain.
  cfg.seed = 42
  return cfg


def checkpoint(path, robot='loaded'):
  if path != 'latest':
    result = Path(path).expanduser().resolve()
    if not result.is_file():
      raise FileNotFoundError(result)
    return result
  experiment = 'as2_velocity' if robot == 'as2' else 'as2_piper_head_orin64_velocity'
  root = ROOT / 'logs/rsl_rl' / experiment
  for run in sorted(root.glob('*'), reverse=True):
    models = list(run.glob('model_*.pt'))
    if models:
      return max(models, key=lambda p: int(p.stem.split('_')[-1]))
  raise FileNotFoundError(f'No checkpoints found under {root}')


def preview(cfg, server):
  from mjlab.scene import Scene
  from mjlab.viewer.viser.scene import ViserMujocoScene
  source = Scene(cfg.scene, device='cpu')
  model = source.compile()
  data = mujoco.MjData(model)
  if model.nkey:
    mujoco.mj_resetDataKeyframe(model, data, 0)
  else:
    raise RuntimeError('Preview model has no initialization keyframe')
  mujoco.mj_forward(model, data)
  if cfg.scene.terrain.terrain_type == 'plane':
    ids = [i for i in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').endswith('_foot_collision')]
    data.qpos[2] -= min(data.geom_xpos[i, 2] - model.geom_size[i, 0] for i in ids)
  elif source.terrain is not None:
    data.qpos[:3] += source.terrain.env_origins[0].cpu().numpy()
  initial = data.qpos.copy()
  scene = ViserMujocoScene.create(server, model, num_envs=1)
  server.gui.add_markdown('**AS2 + PiPER + UMI + Orin64**\n\nStatic preview — no policy or walking simulation. Drag the scene to orbit; scroll to zoom.')
  yaw = server.gui.add_slider('Preview body yaw', min=-180, max=180, step=5, initial_value=0)
  reset = server.gui.add_button('Reset preview pose')
  @reset.on_click
  def reset_pose(_):
    yaw.value = 0
  with server.gui.add_folder('Display'):
    scene.create_visualization_gui(camera_distance=1.8, camera_azimuth=135, camera_elevation=-20, show_debug_viz_control=False)
  @server.on_client_connect
  def connected(client):
    client.camera.position = (1.1, -1.5, 0.9)
    client.camera.look_at = (0, 0, 0)
    print(f'[GUI] Browser connected: {client.client_id}', flush=True)
  print(f'[GUI] Preview ready: mass={model.body_mass.sum():.6f} kg; CPU only; no checkpoint loaded', flush=True)
  try:
    while True:
      data.qpos[:] = initial
      angle = np.deg2rad(yaw.value) / 2
      data.qpos[3:7] = (np.cos(angle), 0, 0, np.sin(angle))
      mujoco.mj_forward(model, data)
      scene.update_from_mjdata(data)
      time.sleep(0.1)
  except KeyboardInterrupt:
    pass
  finally:
    server.stop()


def policy(cfg, server, args):
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.viewer import ViserPlayViewer
  from src.tasks.velocity.config.as2_piper_head.rl_cfg import unitree_as2_piper_head_ppo_runner_cfg
  from src.tasks.velocity.rl import VelocityOnPolicyRunner
  path = checkpoint(args.checkpoint, args.robot)
  if args.robot == 'as2':
    from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg
    rl = unitree_as2_ppo_runner_cfg()
  else:
    from src.tasks.velocity.config.as2_piper_head.rl_cfg import unitree_as2_piper_head_ppo_runner_cfg
    rl = unitree_as2_piper_head_ppo_runner_cfg()
  print(f'[GUI] Loading checkpoint: {path}', flush=True)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device), clip_actions=rl.clip_actions)
  runner = VelocityOnPolicyRunner(env, asdict(rl), device=args.device)
  runner.load(str(path), load_cfg={'actor': True}, strict=True, map_location=args.device)
  inference = runner.get_inference_policy(device=args.device)
  class PausedViewer(ViserPlayViewer):
    def setup(self):
      super().setup()
      command = self.env.unwrapped.command_manager.get_term('twist')
      command._joystick_enabled.value = True
      for slider in command._joystick_sliders:
        slider.value = 0.0
      self.pause()
      self._sync_ui_state()
  server.gui.add_markdown(f'**Robot:** {args.robot}  \n**Checkpoint:** `{path.name}`\n\nTerrain: **{args.terrain}**. Start paused, commands zero. Click Play, then use Commands → Twist sliders. Rough/slope/stairs are evaluation conditions outside flat training.')
  try:
    with torch.inference_mode():
      PausedViewer(env, inference, frame_rate=30, viser_server=server).run()
  finally:
    env.close()
    server.stop()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--mode', choices=('preview', 'policy'), default='preview')
  parser.add_argument('--robot', choices=('loaded', 'as2'), default='loaded')
  parser.add_argument('--checkpoint', default='latest')
  parser.add_argument('--terrain', choices=('flat', 'rough', 'slope', 'stairs'), default='flat')
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--host', default='127.0.0.1')
  parser.add_argument('--port', type=int, default=8090)
  args = parser.parse_args()
  import socket
  with socket.socket() as sock:
    sock.bind((args.host, args.port))
  cfg = environment(args.terrain, args.robot)
  server = viser.ViserServer(host=args.host, port=args.port, label='AS2 PiPER Orin64' if args.robot == 'loaded' else 'AS2')
  if args.mode == 'preview':
    preview(cfg, server)
  else:
    policy(cfg, server, args)


if __name__ == '__main__':
  main()
