"""Render recorded evaluation trajectories on CPU; no policy or GPU simulation."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from as2_gui import environment
from as2_gui_assets import ROOT
from mjlab.scene import Scene


def plots(folder, data, config, summary):
  cases = [x['case'] for x in summary]
  fig, axes = plt.subplots(2, 2, figsize=(14, 8))
  panels = [
    ('velocity_xy_rmse_mps', 'XY velocity RMSE (m/s)'),
    ('tilt_max_deg', 'Mean trial maximum tilt (deg)'),
    ('contact_slip_mean_mps', 'Contact-foot sliding speed (m/s)'),
    ('torque_saturation_fraction', 'Actuator saturation fraction'),
  ]
  for ax, (key, label) in zip(axes.flat, panels):
    values = [x[key] or 0 for x in summary]
    ax.bar(range(len(cases)), values, color=['#c45b52' if 'stress' in name else '#397da9' for name in cases])
    ax.set_xticks(range(len(cases)), cases, rotation=55, ha='right', fontsize=7)
    ax.set_ylabel(label)
    ax.grid(axis='y', alpha=0.25)
  log = folder.parent / f'evaluation_{config["terrain"]}.log'
  warning = log.exists() and 'Warning: opt.ccd_iterations' in log.read_text(errors='replace')
  qualifier = ' — CCD warnings: diagnostic only' if warning else ''
  model_label = 'Fixed head PiPER + UMI + Orin64' if config.get('robot', 'loaded') == 'loaded' else 'AS2 only'
  fig.suptitle(f'{model_label} — {config["terrain"]}, {Path(config["checkpoint"]).stem}{qualifier}')
  fig.tight_layout()
  fig.savefig(folder / 'stability_metrics.png', dpi=150)
  plt.close(fig)
  selected = [n for n in ['stand', 'forward_0p8', 'forward_1p5', 'push_lateral_0p5'] if n in cases]
  if not selected:
    selected = cases[:3]
  fig, axs = plt.subplots(len(selected), 2, figsize=(13, 2.5 * len(selected)), squeeze=False)
  for row, name in enumerate(selected):
    j = cases.index(name) * config['repeats']
    valid = data['valid'][:, j]
    times = data['time'][valid]
    axs[row, 0].plot(times, data['command'][valid, j, 0], '--', label='command vx')
    axs[row, 0].plot(times, data['vel_b'][valid, j, 0], label='actual vx')
    axs[row, 0].set_ylabel(f'{name}\nvx (m/s)')
    axs[row, 1].plot(times, data['roll_deg'][valid, j], label='roll')
    axs[row, 1].plot(times, data['pitch_deg'][valid, j], label='pitch')
    axs[row, 1].set_ylabel('Body angle (deg)')
    for ax in axs[row]:
      ax.axvline(8, color='gray', alpha=0.3)
      ax.set_xlabel('Time (s)')
      ax.legend(loc='upper right', fontsize=7)
      ax.grid(alpha=0.2)
  if warning:
    fig.suptitle('CCD convergence warnings — diagnostic trajectories only')
  fig.tight_layout()
  fig.savefig(folder / 'tracking_and_attitude.png', dpi=150)
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('folder', type=Path)
  parser.add_argument('--robot', choices=['loaded', 'as2'], default=None,
                      help='Robot variant; defaults to config.json (loaded for older results).')
  parser.add_argument('--trial', type=int, default=None,
                      help='Repeat index within each case; default selects first failed trial, or trial 0.')
  parser.add_argument('--plots-only', action='store_true')
  args = parser.parse_args()
  folder = args.folder.resolve()
  config = json.loads((folder / 'config.json').read_text())
  robot = args.robot or config.get('robot', 'loaded')
  if config.get('robot', 'loaded') != robot:
    raise ValueError(f'Results were generated for {config.get("robot", "loaded")}, not {robot}')
  summary = json.loads((folder / 'summary.json').read_text())
  data = np.load(folder / 'trajectories.npz')
  manifest = {'robot': robot, 'terrain': config['terrain'], 'checkpoint': config['checkpoint'],
              'step_dt': float(config['step_dt']), 'stride': 4, 'fps': 1 / (config['step_dt'] * 4),
              'frame_time_origin_s': 0.0, 'videos': []}
  plots(folder, data, config, summary)
  if args.plots_only:
    return
  cfg = environment(config['terrain'], robot)
  if config['terrain'] != 'flat':
    cfg.scene.terrain.terrain_generator.size = tuple(config['terrain_size_m'])
  model = Scene(cfg.scene, device='cpu').compile()
  model.vis.global_.offwidth = 640
  model.vis.global_.offheight = 360
  model.vis.quality.offsamples = 0
  state = mujoco.MjData(model)
  render = mujoco.Renderer(model, height=360, width=640)
  camera = mujoco.MjvCamera()
  camera.distance = 1.8
  camera.azimuth = 135
  camera.elevation = -18
  opts = mujoco.MjvOption()
  opts.geomgroup[3:] = False
  body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/base_link')
  font_file = ROOT / '.cache/gui-sysroot/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
  font = ImageFont.truetype(str(font_file), 13) if font_file.exists() else ImageFont.load_default()
  names = [x[0] for x in config['cases']]
  choose = ['forward_0p8', 'forward_1p5', 'friction_0p3', 'push_lateral_0p5'] if config['terrain'] == 'flat' else [names[1]]
  choose = [n for n in choose if n in names]
  if not choose:
    choose = [n for n in ['forward_2p0', 'fast_diagonal'] if n in names]
  stride = 4
  fps = 1 / (config['step_dt'] * stride)
  try:
    for name in choose:
      base = names.index(name) * config['repeats']
      # Show the first failed trial when present; otherwise the first trial.
      if args.trial is not None:
        if not 0 <= args.trial < config['repeats']:
          raise ValueError(f'--trial must be in [0, {config["repeats"] - 1}]')
        trial = base + args.trial
      else:
        trial = next((j for j in range(base, base + config['repeats']) if data['done'][:, j].any()), base)
      failures = np.flatnonzero(data['done'][:, trial])
      end = int(failures[0]) if len(failures) else len(data['time'])
      if end == 0:
        continue
      filename = folder / f'{name}.mp4'
      manifest['videos'].append({'case': name, 'trial': trial - base,
                                 'first_failure_s': float(data['time'][end]) if len(failures) else None,
                                 'first_frame_time_s': float(data['time'][0]),
                                 'video': filename.name})
      last = None
      with imageio.get_writer(filename, fps=fps, codec='libx264', quality=7, macro_block_size=1) as writer:
        for k in range(0, end, stride):
          state.qpos[:] = data['qpos'][k, trial]
          mujoco.mj_forward(model, state)
          camera.lookat[:] = state.xpos[body] + np.array([0, 0, 0.07])
          render.update_scene(state, camera=camera, scene_option=opts)
          render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
          render.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
          frame = Image.fromarray(render.render())
          draw = ImageDraw.Draw(frame)
          draw.rectangle((0, 0, 640, 64), fill=(15, 23, 31))
          command = data['command'][k, trial]
          vel = data['vel_b'][k, trial]
          draw.text((8, 4), f'{robot} | {name} | {Path(config["checkpoint"]).stem} | trial {trial-base} | t={data["time"][k]:.2f}s', font=font, fill='white')
          draw.text((8, 24), f'cmd vx/vy/yaw: {command[0]:.2f}/{command[1]:.2f}/{command[2]:.2f} | actual vx/vy: {vel[0]:.2f}/{vel[1]:.2f}', font=font, fill='white')
          draw.text((8, 44), f'roll/pitch: {data["roll_deg"][k,trial]:.1f}/{data["pitch_deg"][k,trial]:.1f} deg | mu={config["cases"][names.index(name)][2]}', font=font, fill='white')
          if 'push' in name and 8 <= data['time'][k] <= 9:
            draw.text((8, 80), 'PUSH: lateral delta-v = 0.5 m/s', font=font, fill='red')
          last = np.asarray(frame)
          writer.append_data(last)
          if k == 300:
            frame.save(folder / f'{name}.png')
        if len(failures) and last is not None:
          frame = Image.fromarray(last)
          ImageDraw.Draw(frame).text((8, 90), f'TERMINATED at {data["time"][end]:.2f}s; auto-reset frames omitted', font=font, fill='red')
          for _ in range(int(fps)):
            writer.append_data(np.asarray(frame))
      print(f'VIDEO_SAVED {filename}', flush=True)
  finally:
    render.close()
    (folder / 'render_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
  main()
