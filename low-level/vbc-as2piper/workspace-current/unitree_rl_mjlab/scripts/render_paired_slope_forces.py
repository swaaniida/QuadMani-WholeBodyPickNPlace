"""Render synchronized loaded-vs-AS2 slope runs with one seeded force sequence."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from as2_gui import environment
from as2_gui_assets import ROOT
from mjlab.scene import Scene


def load_run(folder: Path, robot: str):
  config = json.loads((folder / 'config.json').read_text())
  if not config.get('force_sequence'):
    raise ValueError(f'{folder} does not contain a force-sequence run')
  data = np.load(folder / 'trajectories.npz')
  cfg = environment(config['terrain'], robot)
  if config['terrain'] != 'flat':
    cfg.scene.terrain.terrain_generator.size = tuple(config['terrain_size_m'])
  if config.get('slope_inverted'):
    cfg.scene.terrain.terrain_generator.sub_terrains['hf_pyramid_slope'].inverted = True
    difficulty = float(config['slope_difficulty'])
    cfg.scene.terrain.terrain_generator.difficulty_range = (difficulty, difficulty)
  model = Scene(cfg.scene, device='cpu').compile()
  model.vis.global_.offwidth = 640
  model.vis.global_.offheight = 360
  model.vis.quality.offsamples = 0
  mjdata = mujoco.MjData(model)
  renderer = mujoco.Renderer(model, height=360, width=640)
  camera = mujoco.MjvCamera()
  camera.distance = 1.9
  camera.elevation = -15
  opts = mujoco.MjvOption()
  opts.geomgroup[3:] = False
  body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/base_link')
  return config, data, model, mjdata, renderer, camera, opts, body


def frame(run, qpos, azimuth):
  _, _, model, data, renderer, camera, opts, body = run
  data.qpos[:] = qpos
  mujoco.mj_forward(model, data)
  camera.lookat[:] = data.xpos[body] + np.array([0, 0, 0.07])
  camera.azimuth = azimuth
  renderer.update_scene(data, camera=camera, scene_option=opts)
  renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
  renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
  return np.asarray(renderer.render())


def draw_force_arrow(image, force_world, gl_camera):
  """Project the applied world force into the current camera view."""
  base = Image.fromarray(image).convert('RGBA')
  overlay = Image.new('RGBA', base.size, (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)
  forward = np.asarray(gl_camera.forward)
  up = np.asarray(gl_camera.up)
  right = np.cross(forward, up)
  force = np.asarray(force_world)
  screen = np.array([force @ right, -(force @ up)], dtype=float)
  norm = np.linalg.norm(screen)
  cx, cy, length = 320, 78, 76
  color = (190, 224, 238, 112)
  if norm > 1e-6:
    direction = screen / norm
    tangent = np.array([-direction[1], direction[0]])
    start = np.array([cx, cy]) - direction * length / 2
    tip = np.array([cx, cy]) + direction * length / 2
    draw.line((*start, *tip), fill=color, width=5)
    head = 13
    draw.polygon([tuple(tip), tuple(tip - direction * head + tangent * 9),
                  tuple(tip - direction * head - tangent * 9)], fill=color)
  return np.asarray(Image.alpha_composite(base, overlay).convert('RGB'))


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--loaded', required=True, type=Path)
  parser.add_argument('--as2', required=True, type=Path)
  parser.add_argument('--output', required=True, type=Path)
  parser.add_argument('--fixed-camera', action='store_true',
                      help='Keep one view for the entire sequence instead of changing at each force event')
  parser.add_argument('--camera-azimuth', type=float, default=135.0)
  args = parser.parse_args()
  loaded = load_run(args.loaded.resolve(), 'loaded')
  as2 = load_run(args.as2.resolve(), 'as2')
  lc, ld = loaded[:2]
  ac, ad = as2[:2]
  if lc['force_sequence'] != ac['force_sequence']:
    raise ValueError('Loaded and AS2 force profiles differ')
  if lc['terrain'] != ac['terrain']:
    raise ValueError('Loaded and AS2 terrains differ')
  if abs(lc['step_dt'] - ac['step_dt']) > 1e-9:
    raise ValueError('Control step sizes differ')
  # Stop both views at the first termination so they remain time-aligned.
  def first_failure(data):
    fail = np.flatnonzero(data['done'][:, 0])
    return int(fail[0]) if len(fail) else len(data['time'])
  end = min(first_failure(ld), first_failure(ad), len(ld['time']), len(ad['time']))
  if end < 1:
    raise RuntimeError('A trial failed before the first renderable sample')
  events = lc['force_sequence']
  step_dt = float(lc['step_dt'])
  stride = 2  # 25 fps for a 50 Hz policy loop, enough to show 0.12 s pulses.
  fps = 1.0 / (step_dt * stride)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  out_path = args.output.resolve()
  fonts = ROOT / '.cache/gui-sysroot/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
  font = ImageFont.truetype(str(fonts), 14) if fonts.exists() else ImageFont.load_default()
  camera_azimuths = [135, 45, -45, 225]
  event_view = 0
  event_idx = -1
  written = 0
  try:
    with imageio.get_writer(str(out_path), fps=fps, codec='libx264', quality=8,
                            macro_block_size=1, pixelformat='yuv420p') as writer:
      for k in range(0, end, stride):
        t = float(ld['time'][k])
        active = next((i for i, e in enumerate(events)
                       if e['time_s'] <= t < e['time_s'] + e['duration_s']), None)
        started = [i for i, e in enumerate(events) if e['time_s'] <= t]
        if started and not args.fixed_camera:
          new_idx = started[-1]
          if new_idx != event_idx:
            event_idx = new_idx
            event_view = event_idx % len(camera_azimuths)
        azimuth = args.camera_azimuth if args.fixed_camera else camera_azimuths[event_view]
        left = frame(loaded, ld['qpos'][k, 0], azimuth)
        right = frame(as2, ad['qpos'][k, 0], azimuth)
        canvas = Image.new('RGB', (1280, 424), (17, 21, 27))
        draw = ImageDraw.Draw(canvas)
        view_label = f'fixed camera @ {azimuth:.0f}°' if args.fixed_camera else f'camera view {event_view + 1}/4'
        draw.text((12, 5), f'{lc["terrain"].capitalize()} walking | t={t:.2f}s | {view_label}', font=font, fill='white')
        draw.text((12, 29), 'PiPER + UMI + Orin64 | own policy', font=font, fill='#8ecbff')
        draw.text((652, 29), 'AS2 only | own policy', font=font, fill='#a7f0a5')
        if active is not None:
          force = events[active]['force_world_N']
          left = draw_force_arrow(left, force, loaded[4].scene.camera[0])
          right = draw_force_arrow(right, force, as2[4].scene.camera[0])
        canvas.paste(Image.fromarray(left), (0, 64))
        canvas.paste(Image.fromarray(right), (640, 64))
        if active is not None:
          e = events[active]
          force = e['force_world_N']
          msg = (f'FORCE {active + 1}/{len(events)}  {e["magnitude_N"]:.0f} N  '
                 f'az={e["azimuth_deg"]:.0f}° elev={e["elevation_deg"]:.0f}°  '
                 f'world xyz=({force[0]:.0f}, {force[1]:.0f}, {force[2]:.0f}) N')
          draw.rectangle((8, 72, 1272, 99), fill=(37, 45, 57))
          draw.text((16, 76), msg, font=font, fill='#ffe29a')
        elif event_idx >= 0:
          draw.text((12, 399), f'Last push: {event_idx + 1}/{len(events)} | next directional force randomized in time',
                    font=font, fill='#ffd58a')
        # Keep policy outcome visible separately from the applied force profile.
        commanded = lc['cases'][0][1]
        draw.text((8, 377),
                  f'cmd vx={commanded[0]:.2f} yaw={commanded[2]:.2f} | '
                  f'actual yaw-rate loaded/AS2={ld["omega_b"][k,0,2]:.2f}/{ad["omega_b"][k,0,2]:.2f} rad/s | '
                  f'body vy={ld["vel_b"][k,0,1]:.2f}/{ad["vel_b"][k,0,1]:.2f} m/s',
                  font=font, fill='white')
        writer.append_data(np.asarray(canvas))
        written += 1
  finally:
    for run in (loaded, as2):
      run[4].close()
  manifest = {
    'video': str(out_path), 'frames': written, 'fps': fps,
    'duration_s': (written - 1) / fps, 'resolution_wh': [1280, 424],
    'terrain': lc['terrain'],
    'robots': {'loaded_checkpoint': lc['checkpoint'], 'as2_checkpoint': ac['checkpoint']},
    'camera_azimuths_deg': [args.camera_azimuth] if args.fixed_camera else camera_azimuths,
    'fixed_camera': args.fixed_camera,
    'fixed_camera_azimuth_deg': args.camera_azimuth if args.fixed_camera else None,
    'force_events_requested': len(events),
    'force_events': events,
    'trial_0_force_event_counts': {
      'loaded': int(sum(np.linalg.norm(ld['applied_force'][int(round(e['time_s']/step_dt)):int(round((e['time_s']+e['duration_s'])/step_dt)), 0], axis=-1).max(initial=0) > 1 for e in events)),
      'as2': int(sum(np.linalg.norm(ad['applied_force'][int(round(e['time_s']/step_dt)):int(round((e['time_s']+e['duration_s'])/step_dt)), 0], axis=-1).max(initial=0) > 1 for e in events)),
    },
    'synchronized_end_sample': end,
    'terminated_before_video_end': end < min(len(ld['time']), len(ad['time'])),
  }
  out_path.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
  print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
  main()
