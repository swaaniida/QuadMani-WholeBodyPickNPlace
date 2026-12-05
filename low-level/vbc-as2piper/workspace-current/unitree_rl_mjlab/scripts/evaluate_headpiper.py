"""Controlled, batched stability evaluation of the finished fixed-arm policy."""

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from as2_gui import environment, checkpoint
from as2_gui_assets import META
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from src.tasks.velocity.config.as2_piper_head.rl_cfg import unitree_as2_piper_head_ppo_runner_cfg
from src.tasks.velocity.rl import VelocityOnPolicyRunner


CASES = [
  ('stand', [0, 0, 0], 0.6, None),
  ('forward_0p3', [0.3, 0, 0], 0.6, None),
  ('forward_0p8', [0.8, 0, 0], 0.6, None),
  ('forward_1p5', [1.5, 0, 0], 0.6, None),
  ('backward_0p5', [-0.5, 0, 0], 0.6, None),
  ('lateral_0p5', [0, 0.5, 0], 0.6, None),
  ('yaw_0p6', [0, 0, 0.6], 0.6, None),
  ('diagonal', [0.5, 0.3, 0.3], 0.6, None),
  ('friction_0p3', [0.5, 0, 0], 0.3, None),
  ('friction_1p6', [0.5, 0, 0], 1.6, None),
  ('push_lateral_0p5', [0.5, 0, 0], 0.6, [0, 0.5, 0, 0, 0, 0]),
  ('push_pitch_0p52', [0.5, 0, 0], 0.6, [0, 0, 0, 0, 0.52, 0]),
  ('stress_friction_0p15', [0.5, 0, 0], 0.15, None),
  ('stress_push_lateral_1p0', [0.5, 0, 0], 0.6, [0, 1, 0, 0, 0, 0]),
]

LIMIT_CASES = [
  ('forward_2p0', [2.0, 0, 0], 0.6, None),
  ('backward_1p0', [-1.0, 0, 0], 0.6, None),
  ('lateral_1p0', [0, 1.0, 0], 0.6, None),
  ('yaw_1p0', [0, 0, 1.0], 0.6, None),
  ('fast_diagonal', [1.5, 1.0, 1.0], 0.6, None),
]


def save_csv(path, rows):
  with path.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def summarize(out, records, cases, repeats, dt):
  arrays = {k: np.stack(v) for k, v in records.items()}
  np.savez_compressed(out / 'trajectories.npz', **arrays)
  times = arrays['time']
  active = times >= 4.0  # 2 s settle, 1 s command ramp, 1 s transient.
  rows = []
  for c, (name, command, mu, push) in enumerate(cases):
    for rep in range(repeats):
      j = c * repeats + rep
      valid = active & arrays['valid'][:, j]
      measured_duration = float(valid.sum() * dt)
      if not np.any(valid):
        # Preserve early failures instead of dropping them from the result set.
        valid[0] = True
      err = arrays['vel_b'][:, j, :2] - arrays['command'][:, j, :2]
      yawerr = arrays['omega_b'][:, j, 2] - arrays['command'][:, j, 2]
      failures = np.flatnonzero(arrays['done'][:, j])
      contact = arrays['contact'][:, j][valid]
      slip = arrays['foot_speed_xy'][:, j][valid]
      row = {
        'case': name, 'trial': rep, 'friction': mu,
        'cmd_vx': command[0], 'cmd_vy': command[1], 'cmd_yaw': command[2],
        'survived': not bool(len(failures)),
        'first_failure_s': float(times[failures[0]]) if len(failures) else None,
        'failure_reason': ('fell_over' if arrays['fell'][:, j].any() else 'illegal_contact') if len(failures) else '',
        'valid_duration_s': measured_duration,
        'velocity_xy_rmse_mps': float(np.sqrt(np.mean(np.sum(err[valid] ** 2, axis=-1)))),
        'yaw_rate_rmse_radps': float(np.sqrt(np.mean(yawerr[valid] ** 2))),
        'roll_rms_deg': float(np.sqrt(np.mean(arrays['roll_deg'][valid, j] ** 2))),
        'pitch_rms_deg': float(np.sqrt(np.mean(arrays['pitch_deg'][valid, j] ** 2))),
        'tilt_max_deg': float(np.max(arrays['tilt_deg'][valid, j])),
        'base_height_min_m': float(np.min(arrays['height'][valid, j])),
        'base_height_std_m': float(np.std(arrays['height'][valid, j])),
        'contact_slip_mean_mps': float(slip[contact].mean()) if contact.any() else None,
        'foot_force_peak_N': float(np.linalg.norm(arrays['force'][valid, j], axis=-1).max()),
        'torque_saturation_fraction': float(arrays['saturated'][valid, j].mean()),
        'com_xy_excursion_m': float(np.linalg.norm(np.ptp(arrays['com_relative'][valid, j, :2], axis=0))),
      }
      if measured_duration == 0:
        for key in list(row)[10:]:
          row[key] = None
      if push is not None:
        good = (np.linalg.norm(err[:, :2], axis=-1) < 0.2) & (np.abs(yawerr) < 0.2) & (arrays['tilt_deg'][:, j] < 10) & arrays['valid'][:, j]
        recovery = None
        window = int(round(1.0 / dt))
        for k in np.flatnonzero(times >= 8.0):
          if k + window <= len(times) and good[k:k + window].all():
            recovery = float(max(0, times[k] - 8.0))
            break
        row['push_recovery_s'] = recovery
      else:
        row['push_recovery_s'] = None
      rows.append(row)
  save_csv(out / 'trials.csv', rows)
  summary = []
  for name, _, mu, _ in cases:
    trials = [r for r in rows if r['case'] == name]
    row = {'case': name, 'trials': repeats, 'survived': sum(r['survived'] for r in trials), 'friction': mu}
    for key in rows[0]:
      if key in ('case', 'trial', 'survived', 'failure_reason', 'friction', 'first_failure_s'):
        continue
      values = [r[key] for r in trials if r[key] is not None]
      row[key] = float(np.mean(values)) if values else None
    summary.append(row)
  save_csv(out / 'summary.csv', summary)
  (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
  # Compact, auditable time series for the first trial of every condition.
  trace = []
  for c, (name, _, _, _) in enumerate(cases):
    j = c * repeats
    for k, t in enumerate(times):
      trace.append({'case': name, 'time_s': float(t), 'valid': bool(arrays['valid'][k, j]),
                    'vx': float(arrays['vel_b'][k, j, 0]), 'vy': float(arrays['vel_b'][k, j, 1]),
                    'yaw_rate': float(arrays['omega_b'][k, j, 2]),
                    'cmd_vx': float(arrays['command'][k, j, 0]), 'cmd_vy': float(arrays['command'][k, j, 1]),
                    'roll_deg': float(arrays['roll_deg'][k, j]), 'pitch_deg': float(arrays['pitch_deg'][k, j]),
                    'height_m': float(arrays['height'][k, j])})
  save_csv(out / 'timeseries.csv', trace)
  print(json.dumps(summary, indent=2), flush=True)


def summarize_force_events(out, events, repeats, dt):
  data = np.load(out / 'trajectories.npz')
  rows = []
  for rep in range(repeats):
    for event in events:
      start = max(0, int(round(event['time_s'] / dt)) - 1)
      stop = min(len(data['time']), int(round((event['time_s'] + event['duration_s']) / dt)) + 1)
      actual = data['applied_force'][start:stop, rep]
      force_peak = float(np.linalg.norm(actual, axis=-1).max(initial=0))
      failed_before = bool(data['done'][:start, rep].any())
      valid = data['valid'][start:stop, rep]
      tilt = data['tilt_deg'][start:stop, rep][valid]
      err = data['vel_b'][start:stop, rep, :2] - data['command'][start:stop, rep, :2]
      err = np.linalg.norm(err[valid], axis=-1)
      rows.append({
        'trial': rep, 'event': event['event'], 'time_s': event['time_s'],
        'azimuth_deg': event['azimuth_deg'], 'elevation_deg': event['elevation_deg'],
        'requested_force_N': event['magnitude_N'], 'applied_force_peak_N': force_peak,
        'applied': force_peak >= event['magnitude_N'] * 0.9,
        'failed_before_event': failed_before,
        'peak_tilt_during_pulse_deg': float(tilt.max()) if tilt.size else None,
        'peak_xy_velocity_error_during_pulse_mps': float(err.max()) if err.size else None,
      })
  save_csv(out / 'force_event_response.csv', rows)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint', default='latest')
  parser.add_argument('--robot', choices=['loaded', 'as2'], default='loaded')
  parser.add_argument('--terrain', choices=['flat', 'rough', 'slope', 'stairs'], default='flat')
  parser.add_argument('--suite', choices=['nominal', 'limits'], default='nominal')
  parser.add_argument('--repeats', type=int, default=8)
  parser.add_argument('--seconds', type=float, default=18)
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--ccd-iterations', type=int, default=None,
                      help='Override terrain-evaluation CCD iteration limit (default: environment config)')
  parser.add_argument('--force-sequence', action='store_true',
                      help='Apply a paired, seeded sequence of directional force pulses (slope only)')
  parser.add_argument('--force-ladder', action='store_true',
                      help='Apply escalating, alternating left/right forces (flat only)')
  parser.add_argument('--force-ladder-max', type=float, default=110.0,
                      help='Maximum force in the flat ladder (N); four levels are max-60,-40,-20,max')
  parser.add_argument('--force-ladder-yaw', type=float, default=0.0,
                      help='Yaw-rate command during a flat force ladder (rad/s)')
  parser.add_argument('--uphill-diagonal', action='store_true',
                      help='Use an inverted slope, 0.25 difficulty, and a 0.15 rad diagonal uphill heading')
  parser.add_argument('--slope-force-max', type=float, default=40.0,
                      help='Maximum force for the 8-direction slope sequence; 130 gives a 70/90/110/130 N ladder')
  parser.add_argument('--output', required=True, type=Path)
  args = parser.parse_args()
  torch.set_num_threads(1)
  path = checkpoint(args.checkpoint, args.robot)
  out = args.output.resolve()
  out.mkdir(parents=True, exist_ok=True)
  if (out / 'trajectories.npz').exists():
    raise FileExistsError(f'Choose a new output directory: {out}')
  if args.force_sequence and args.force_ladder:
    parser.error('Choose only one of --force-sequence or --force-ladder')
  if args.uphill_diagonal and (args.terrain != 'slope' or not args.force_sequence):
    parser.error('--uphill-diagonal requires --terrain slope --force-sequence')
  force_events = []
  if args.force_sequence or args.force_ladder:
    required_terrain = 'slope' if args.force_sequence else 'flat'
    if args.terrain != required_terrain:
      parser.error(f'--{"force-sequence" if args.force_sequence else "force-ladder"} requires --terrain {required_terrain}')
    rng = np.random.default_rng(20261110)
    if args.force_sequence:
      angles = np.arange(8, dtype=float) * (2 * np.pi / 8)
      order = rng.permutation(len(angles))
      if args.slope_force_max == 40.0:
        magnitudes = [40.0] * 8
      elif args.slope_force_max >= 70:
        levels = [args.slope_force_max - 60, args.slope_force_max - 40,
                  args.slope_force_max - 20, args.slope_force_max]
        magnitudes = [value for level in levels for value in (level, level)]
      else:
        parser.error('--slope-force-max must be 40 or at least 70 N')
      elevations = [15.0 if i % 2 == 0 else -15.0 for i in range(8)]
      duration = 0.12 if args.slope_force_max == 40.0 else 0.18
      case_name = 'slope_uphill_diagonal_force_sequence' if args.uphill_diagonal else 'slope_randomized_force_sequence'
      command = [0.3, 0, 0]
      first_time = 3.2
      interval_range = (0.85, 1.35)
      profile_name = 'randomized_8_direction_slope'
    else:
      if args.force_ladder_max < 70:
        parser.error('--force-ladder-max must be at least 70 N')
      angles = np.deg2rad([90, 270] * 4)
      order = np.arange(8)
      levels = [args.force_ladder_max - 60, args.force_ladder_max - 40,
                args.force_ladder_max - 20, args.force_ladder_max]
      magnitudes = [value for level in levels for value in (level, level)]
      elevations = [0.0] * 8
      duration = 0.18
      case_name = 'flat_escalating_lateral_force_ladder'
      command = [0.3, 0, args.force_ladder_yaw]
      first_time = 3.2
      interval_range = (0.95, 1.30)
      profile_name = f'alternating_left_right_flat_force_ladder_max_{args.force_ladder_max:g}N_yaw_{args.force_ladder_yaw:g}radps'
    times = [first_time]
    for interval in rng.uniform(*interval_range, size=len(angles) - 1):
      times.append(times[-1] + float(interval))
    for i, (t0, direction_idx) in enumerate(zip(times, order)):
      azimuth = float(angles[direction_idx])
      elevation = float(np.deg2rad(elevations[i]))
      magnitude = magnitudes[i]
      force = magnitude * np.array([np.cos(elevation) * np.cos(azimuth),
                                    np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
      force_events.append({'event': i + 1, 'time_s': t0, 'duration_s': duration,
                           'magnitude_N': magnitude, 'azimuth_deg': float(np.rad2deg(azimuth)),
                           'elevation_deg': elevations[i], 'force_world_N': force.tolist()})
    if times[-1] + duration > args.seconds:
      parser.error('Simulation duration is too short for all scheduled force events')
    cases = [(case_name, command, 0.6, None)]
  else:
    cases = CASES if args.terrain == 'flat' else [CASES[i] for i in (0, 1, 2, 6)]
  if args.suite == 'limits':
    if args.terrain != 'flat':
      raise ValueError('The limits suite uses flat terrain')
    cases = LIMIT_CASES
  repeats = args.repeats
  count = len(cases) * repeats
  cfg = environment(args.terrain, args.robot)
  if args.uphill_diagonal:
    sub = cfg.scene.terrain.terrain_generator.sub_terrains['hf_pyramid_slope']
    sub.inverted = True  # center is low; walking outward climbs the slope
    cfg.scene.terrain.terrain_generator.difficulty_range = (0.25, 0.25)
  if args.ccd_iterations is not None:
    if args.ccd_iterations < 1:
      parser.error('--ccd-iterations must be positive')
    cfg.sim.mujoco.ccd_iterations = args.ccd_iterations
  if args.terrain != 'flat':
    # Keep a 12-second forward trajectory inside the tested terrain patch.
    cfg.scene.terrain.terrain_generator.size = (20.0, 20.0)
  cfg.scene.num_envs = count
  cfg.episode_length_s = args.seconds + 10
  for key in ('push_robot', 'base_com', 'encoder_bias', 'randomize_terrain'):
    cfg.events.pop(key, None)
  cfg.events['foot_friction'].params['ranges'] = (0.6, 0.6)
  cfg.events['reset_base'].params['pose_range'] = {'yaw': (0.15, 0.15)} if args.uphill_diagonal else {'yaw': (-0.03, 0.03)}
  cfg.events['reset_robot_joints'].params['position_range'] = (-0.01, 0.01)
  if args.robot == 'as2':
    from src.tasks.velocity.config.as2.rl_cfg import unitree_as2_ppo_runner_cfg
    rl = unitree_as2_ppo_runner_cfg()
  else:
    rl = unitree_as2_piper_head_ppo_runner_cfg()
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=rl.clip_actions)
  runner = VelocityOnPolicyRunner(wrapped, asdict(rl), device=args.device)
  runner.load(str(path), load_cfg={'actor': True}, strict=True, map_location=args.device)
  inference = runner.get_inference_policy(device=args.device)
  robot = env.scene['robot']
  command_term = env.command_manager.get_term('twist')
  current = torch.zeros((count, 3), device=args.device)
  command_term.compute = lambda dt: command_term.vel_command_b.copy_(current)
  foot_names = [name for name in robot.geom_names if name.endswith('_foot_collision')]
  sites, _ = robot.find_sites([x.replace('_foot_collision', '') for x in foot_names], preserve_order=True)
  geom_ids = [mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_GEOM, 'robot/' + n) for n in foot_names]
  for i, (_, _, mu, _) in enumerate(cases):
    for g in geom_ids:
      env.sim.model.geom_friction[i * repeats:(i + 1) * repeats, g, 0] = mu
  model = env.sim.mj_model
  root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot/base_link')
  if root_body_id < 0:
    raise RuntimeError('Could not find robot/base_link for external force application')
  scene_body_mass = float(model.body_mass.sum())
  limits = np.abs(model.actuator_forcerange).max(axis=1)
  if np.any(limits <= 0):
    raise RuntimeError('Expected explicit actuator force limits')
  # Body masses are authoritative for the exact fixed payload CoM.
  robot_bodies = [i for i in range(model.nbody) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('robot/')]
  robot_mass = float(model.body_mass[robot_bodies].sum())
  body_ids = [i for i, name in enumerate(robot.body_names)]
  masses = torch.as_tensor(model.body_mass[robot_bodies], device=args.device, dtype=torch.float32)
  if len(masses) != len(body_ids):
    raise RuntimeError('Robot body indexing mismatch')
  config = {'robot': args.robot, 'checkpoint': str(path), 'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'terrain': args.terrain, 'suite': args.suite, 'seed': 42, 'repeats': repeats, 'seconds': args.seconds,
            'ccd_iterations': cfg.sim.mujoco.ccd_iterations,
            'contact_sensor_maxmatch': cfg.sim.contact_sensor_maxmatch,
            'terrain_size_m': (20, 20) if args.terrain != 'flat' else None,
            'uphill_diagonal': args.uphill_diagonal,
            'slope_difficulty': 0.25 if args.uphill_diagonal else (0.2 if args.terrain == 'slope' else None),
            'slope_inverted': bool(args.uphill_diagonal),
            'step_dt': env.step_dt, 'mass_kg': robot_mass, 'robot_mass_kg': robot_mass,
            'scene_body_mass_sum_including_static_terrain_kg': scene_body_mass,
            'foot_order': foot_names,
            'cases': cases, 'payload': json.loads(META.read_text()) if args.robot == 'loaded' else None,
            'initial_yaw_rad': [0.15, 0.15] if args.uphill_diagonal else [-0.03, 0.03],
            'initial_joint_offsets_rad': [-0.01, 0.01],
            'settle_seconds': 2, 'command_ramp_seconds': 1, 'measurement_start_seconds': 4,
            'push_time_seconds': 8, 'noise': False, 'encoder_bias': False, 'com_randomization': False,
            'force_sequence': force_events,
            'failures': 'Official fell_over/illegal_contact; exclude reset step and all later samples',
            'recovery': 'XY velocity error <0.2m/s, yaw error <0.2rad/s, tilt <10deg continuously for 1s'}
  (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
  if force_events:
    (out / 'force_events.json').write_text(json.dumps({
      'frame': 'world', 'application_body': 'robot/base_link',
      'profile_seed': 20261110, 'same_profile_for_all_repeats_and_robots': True,
      'profile': profile_name,
      'events': force_events,
    }, indent=2) + '\n')
  desired = torch.tensor(np.repeat([c[1] for c in cases], repeats, axis=0), device=args.device, dtype=torch.float32)
  records = {k: [] for k in ['time', 'qpos', 'command', 'valid', 'done', 'fell', 'vel_b', 'omega_b',
                            'roll_deg', 'pitch_deg', 'tilt_deg', 'height', 'force', 'contact', 'foot_speed_xy',
                            'saturated', 'torque', 'com_relative', 'applied_force']}
  alive = np.ones(count, dtype=bool)
  start = time.monotonic()
  try:
    with torch.inference_mode():
      for step in range(int(round(args.seconds / env.step_dt))):
        t = step * env.step_dt
        current.copy_(desired * min(1, max(0, t - 2)))
        command_term.vel_command_b.copy_(current)
        if force_events:
          applied = env.sim.data.xfrc_applied
          applied.zero_()
          active_event = next((event for event in force_events
                               if event['time_s'] <= t < event['time_s'] + event['duration_s']), None)
          if active_event is not None and alive.any():
            ids = torch.as_tensor(np.flatnonzero(alive), device=args.device, dtype=torch.long)
            vector = torch.as_tensor(active_event['force_world_N'], device=args.device, dtype=torch.float32)
            applied[ids, root_body_id, :3] = vector
        if step == int(round(8 / env.step_dt)):
          for c, (_, _, _, push) in enumerate(cases):
            if push is not None:
              ids = torch.arange(c * repeats, (c + 1) * repeats, device=args.device)
              vel = robot.data.root_link_vel_w[ids].clone()
              vel += torch.tensor(push, device=args.device)
              robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
          env.scene.write_data_to_sim()
          env.sim.forward()
          env.sim.sense()
        obs = wrapped.get_observations()
        _, _, dones, _ = wrapped.step(inference(obs))
        done = dones.cpu().numpy().astype(bool)
        firstdone = alive & done
        alive &= ~done
        q = robot.data.root_link_quat_w
        w, x, y, z = q.unbind(-1)
        roll = torch.atan2(2 * (w*x + y*z), 1 - 2*(x*x + y*y))
        pitch = torch.asin(torch.clamp(2*(w*y-z*x), -1, 1))
        tilt = torch.acos(torch.clamp(1 - 2*(x*x+y*y), -1, 1))
        forces = env.scene.sensors['feet_ground_contact'].data.force
        contact = (env.scene.sensors['feet_ground_contact'].data.found > 0) & (torch.abs(forces[..., 2]) > 5.0)
        torque = env.sim.data.actuator_force
        com = (robot.data.body_com_pos_w * masses[None, :, None]).sum(1) / masses.sum()
        values = {
          'time': np.asarray(t + env.step_dt), 'qpos': env.sim.data.qpos,
          'command': current, 'valid': alive.copy(), 'done': firstdone,
          'fell': env.termination_manager.get_term('fell_over') & torch.as_tensor(firstdone, device=args.device),
          'vel_b': robot.data.root_link_lin_vel_b, 'omega_b': robot.data.root_link_ang_vel_b,
          'roll_deg': torch.rad2deg(roll), 'pitch_deg': torch.rad2deg(pitch), 'tilt_deg': torch.rad2deg(tilt),
          'height': robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2],
          'force': forces, 'contact': contact,
          'foot_speed_xy': torch.linalg.vector_norm(robot.data.site_lin_vel_w[:, sites, :2], dim=-1),
          'torque': torque,
          'applied_force': env.sim.data.xfrc_applied[:, root_body_id, :3],
          'saturated': torch.abs(torque) >= torch.as_tensor(limits * 0.98, device=args.device),
          'com_relative': com - robot.data.root_link_pos_w,
        }
        for key, val in values.items():
          records[key].append(val.cpu().numpy().copy() if hasattr(val, 'cpu') else np.array(val, copy=True))
        if step % 100 == 0:
          print(f'EVAL t={t:.1f}s alive={alive.sum()}/{count} wall={time.monotonic()-start:.1f}s', flush=True)
    summarize(out, records, cases, repeats, env.step_dt)
    if force_events:
      summarize_force_events(out, force_events, repeats, env.step_dt)
  finally:
    env.close()


if __name__ == '__main__':
  main()
