"""Compare paired AS2 and AS2+PiPER stability runs without mixing checkpoints."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


GROUPS = ('flat', 'flat_limits', 'rough', 'slope', 'stairs')
PAIR_FIELDS = ('terrain', 'suite', 'seed', 'repeats', 'seconds', 'terrain_size_m',
               'step_dt', 'cases', 'initial_yaw_rad', 'initial_joint_offsets_rad',
               'settle_seconds', 'command_ramp_seconds', 'measurement_start_seconds',
               'push_time_seconds', 'noise', 'encoder_bias', 'com_randomization',
               'foot_order', 'recovery')


def warning_count(root, group):
  name = {'flat': 'evaluation.log', 'flat_limits': 'evaluation_limits.log'}.get(
    group, f'evaluation_{group}.log')
  path = root / name
  return path.read_text(errors='replace').count('Warning: opt.ccd_iterations') if path.is_file() else None


def load_group(root, group):
  folder = root / group
  required = [folder / name for name in ('config.json', 'summary.json', 'trials.csv', 'trajectories.npz')]
  if not all(p.is_file() for p in required):
    return None
  config = json.loads(required[0].read_text())
  inferred = []
  if 'suite' not in config:
    config['suite'] = 'limits' if group == 'flat_limits' else 'nominal'
    inferred.append('suite=' + config['suite'])
  return {'folder': folder, 'config': config, 'summary': json.loads(required[1].read_text()),
          'trials': list(csv.DictReader(required[2].open())), 'data': np.load(required[3]),
          'warnings': warning_count(root, group), 'inferred': inferred}


def fmt(x, digits=3):
  return '—' if x is None else f'{x:.{digits}f}'


def motion_metrics(run, case_index, case, repeats):
  arrays, config = run['data'], run['config']
  sl = slice(case_index * repeats, (case_index + 1) * repeats)
  valid = arrays['valid'][:, sl] & (arrays['time'][:, None] >= config.get('measurement_start_seconds', 4))
  if not valid.any():
    return {'actual_vx': None, 'actual_vy': None, 'actual_yaw': None,
            'command_rmse_mps': None, 'translation_achievement': None,
            'yaw_achievement': None}
  # velocity samples have xyz components; tracking cases command XY only.
  vel = arrays['vel_b'][:, sl, :2][valid]
  omega = arrays['omega_b'][:, sl, 2][valid]
  cmd = np.asarray(case[1], dtype=float)
  cmdv = np.broadcast_to(cmd[:2], vel.shape)
  rmse = float(np.sqrt(np.mean(np.sum((vel - cmdv) ** 2, axis=1))))
  speed = float(np.linalg.norm(cmd[:2]))
  achievement = None if speed < 1e-8 else float(np.mean(vel @ cmd[:2]) / (speed * speed))
  yaw_achievement = None if abs(float(cmd[2])) < 1e-8 else float(omega.mean() / float(cmd[2]))
  return {'actual_vx': float(vel[:, 0].mean()), 'actual_vy': float(vel[:, 1].mean()),
          'actual_yaw': float(omega.mean()), 'command_rmse_mps': rmse,
          'translation_achievement': achievement, 'yaw_achievement': yaw_achievement}


def stand_load_metrics(run):
  """Summarize raw flat/stand support forces and CoM offsets after settling."""
  config, arrays = run['config'], run['data']
  cases = [case[0] for case in config['cases']]
  if 'stand' not in cases:
    return None
  case_index = cases.index('stand')
  repeats = config['repeats']
  sl = slice(case_index * repeats, (case_index + 1) * repeats)
  valid = arrays['valid'][:, sl] & (arrays['time'][:, None] >= config.get('measurement_start_seconds', 4))
  if not valid.any():
    return {'valid_samples': 0, 'front_vertical_force_fraction': None,
            'rear_vertical_force_fraction': None, 'com_relative_world_mean_m': None,
            'com_relative_body_mean_m': None}
  order = config['foot_order']
  front = [i for i, name in enumerate(order) if name.startswith(('FL', 'FR'))]
  rear = [i for i, name in enumerate(order) if name.startswith(('RL', 'RR'))]
  if len(front) != 2 or len(rear) != 2:
    raise ValueError(f'Expected FL/FR/RL/RR foot order, got {order}')
  force = np.abs(arrays['force'][:, sl, :, 2][valid])
  total = force.sum(axis=1)
  safe_total = np.where(total > 1e-8, total, np.nan)
  front_fraction = np.nanmean(force[:, front].sum(axis=1) / safe_total)
  rear_fraction = np.nanmean(force[:, rear].sum(axis=1) / safe_total)
  com_world = arrays['com_relative'][:, sl][valid]
  qpos = arrays['qpos'][:, sl][valid]
  quat_wxyz = qpos[:, 3:7]
  com_body = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]]).inv().apply(com_world)
  return {'valid_samples': int(valid.sum()),
          'front_vertical_force_fraction': float(front_fraction),
          'rear_vertical_force_fraction': float(rear_fraction),
          'com_relative_world_mean_m': np.mean(com_world, axis=0).tolist(),
          'com_relative_body_mean_m': np.mean(com_body, axis=0).tolist()}


def main():
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--loaded-root', type=Path, required=True)
  p.add_argument('--as2-root', type=Path, required=True)
  p.add_argument('--output', type=Path, required=True)
  args = p.parse_args()
  roots = {'loaded': args.loaded_root.resolve(), 'as2': args.as2_root.resolve()}
  out = args.output.resolve()
  out.mkdir(parents=True, exist_ok=True)
  records, checks, stand_rows = [], [], []
  for group in GROUPS:
    a, b = load_group(roots['loaded'], group), load_group(roots['as2'], group)
    if a is None or b is None:
      checks.append({'group': group, 'paired': False, 'reason': 'missing completed result files'})
      continue
    mismatches = [key for key in PAIR_FIELDS if a['config'].get(key) != b['config'].get(key)]
    if a['config'].get('robot', 'loaded') != 'loaded' or b['config'].get('robot', 'as2') != 'as2':
      mismatches.append('robot identity')
    checks.append({'group': group, 'paired': not mismatches, 'mismatches': mismatches,
                   'legacy_metadata_inferred': {'loaded': a['inferred'], 'as2': b['inferred']},
                   'loaded_checkpoint': a['config'].get('checkpoint'),
                   'as2_checkpoint': b['config'].get('checkpoint'),
                   'loaded_checkpoint_sha256': a['config'].get('checkpoint_sha256'),
                   'as2_checkpoint_sha256': b['config'].get('checkpoint_sha256')})
    if mismatches:
      continue
    pair_definitive = a['warnings'] == 0 and b['warnings'] == 0
    if group == 'flat':
      for robot, run in (('loaded', a), ('as2', b)):
        load = stand_load_metrics(run)
        if load is not None:
          stand_rows.append({'robot': robot, 'definitive': pair_definitive,
                             'ccd_warning_count': run['warnings'], 'mass_kg': run['config'].get('mass_kg'),
                             **load})
    for ci, case in enumerate(a['config']['cases']):
      name = case[0]
      for robot, run in (('loaded', a), ('as2', b)):
        summary = next(x for x in run['summary'] if x['case'] == name)
        motion = motion_metrics(run, ci, case, run['config']['repeats'])
        trials = [x for x in run['trials'] if x['case'] == name]
        mass = run['config'].get('mass_kg')
        force = summary.get('foot_force_peak_N')
        records.append({
          'group': group, 'case': name, 'robot': robot,
          'definitive': pair_definitive, 'ccd_warning_count': run['warnings'],
          'survived': int(summary['survived']), 'trials': int(summary['trials']),
          'survival_fraction': float(summary['survived']) / max(1, int(summary['trials'])),
          'command_rmse_mps': motion['command_rmse_mps'],
          'translation_achievement_projection_ratio': motion['translation_achievement'],
          'yaw_achievement_ratio': motion['yaw_achievement'],
          'actual_mean_vx_mps': motion['actual_vx'], 'actual_mean_vy_mps': motion['actual_vy'],
          'actual_mean_yaw_rate_radps': motion['actual_yaw'],
          'mean_xy_velocity_rmse_mps': summary.get('velocity_xy_rmse_mps'),
          'mean_yaw_rate_rmse_radps': summary.get('yaw_rate_rmse_radps'),
          'worst_trial_tilt_deg': max((float(x['tilt_max_deg']) for x in trials if x.get('tilt_max_deg')), default=None),
          'contact_slip_mean_mps': summary.get('contact_slip_mean_mps'),
          'torque_saturation_fraction': summary.get('torque_saturation_fraction'),
          'foot_force_peak_N': force,
          'foot_force_peak_body_weight': float(force) / (float(mass) * 9.81) if force is not None and mass else None,
          'mass_kg': mass, 'push_recovery_s': summary.get('push_recovery_s'),
        })
  if not any(x['paired'] for x in checks):
    raise SystemExit('No paired groups: see missing files or config mismatches.')
  fields = list(records[0]) if records else ['group', 'case', 'robot']
  with (out / 'comparison.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
  with (out / 'stand_load_distribution.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(stand_rows[0]) if stand_rows else ['robot'])
    writer.writeheader(); writer.writerows(stand_rows)
  (out / 'comparison.json').write_text(json.dumps({'pair_checks': checks, 'results': records,
      'flat_stand_load_distribution': stand_rows}, indent=2) + '\n')
  lines = ['# Paired AS2 stability comparison', '',
    'Each robot is evaluated with its own final policy checkpoint. Paired groups require matching seed, commands, repeat count, duration, terrain, initialization randomization, and measurement timing.', '',
    'This comparison contains one training seed/run per robot. Since each robot uses its own policy, observed differences combine hardware/model and learned-policy effects; they do not isolate a causal hardware effect and should not be used to rank hardware intrinsically.', '',
    'Survival and command execution are separate: survival counts official termination-free trials; translation achievement is the mean velocity projection along the commanded XY vector divided by commanded speed squared (1.0 means matching average commanded translation). This does not certify full trajectory tracking.', '',
    'The push protocol applies the same instantaneous Δv in world coordinates to both robots. It is the same kinematic disturbance, not the same force or impulse; the heavier loaded robot therefore receives a larger equivalent translational impulse. Raw peak foot force (N) and force divided by body weight are both reported. Larger raw force alone is not interpreted as poorer stability.', '',
    'The loaded branch models PiPER+UMI as a fixed payload with arm joints held at 0 rad; its visual arm geometry is evaluation-only and has no arm collision geometry. Moving-arm interaction, object contact, and payload flexibility are outside this comparison.', '',
    'Flat stand load distribution uses raw saved foot force after the 4 s measurement start. Front/rear fractions are mean per-sample sums of absolute vertical foot forces divided by the total absolute vertical force. CoM is the saved mass-weighted CoM minus root position: both world-relative and quaternion-rotated body-relative mean offsets are shown. These describe static load shift and are not a formal stability margin.', '',
    'Groups with any `opt.ccd_iterations` warning are marked diagnostic and excluded from definitive comparisons. For the supplied prior loaded results, rough (4386 warnings) and slope (121) are diagnostic only; stairs and flat groups remain eligible if the paired AS2 run is warning-free.', '',
    '| Group | Case | Robot | Survival | XY RMSE | Yaw RMSE | XY projection ratio | Yaw achievement ratio | Actual vx/vy/yaw | Worst tilt° | Slip m/s | Torque sat. | Peak foot N / BW | CCD warnings |',
    '|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
  for r in records:
    lines.append(f"| {r['group']} | {r['case']} | {r['robot']} | {r['survived']}/{r['trials']} | {fmt(r['command_rmse_mps'])} | {fmt(r['mean_yaw_rate_rmse_radps'])} | {fmt(r['translation_achievement_projection_ratio'])} | {fmt(r['yaw_achievement_ratio'])} | {fmt(r['actual_mean_vx_mps'])}/{fmt(r['actual_mean_vy_mps'])}/{fmt(r['actual_mean_yaw_rate_radps'])} | {fmt(r['worst_trial_tilt_deg'],2)} | {fmt(r['contact_slip_mean_mps'])} | {fmt(r['torque_saturation_fraction'],4)} | {fmt(r['foot_force_peak_N'],1)} / {fmt(r['foot_force_peak_body_weight'],3)} | {r['ccd_warning_count']}" + ('' if r['definitive'] else ' (diagnostic)') + ' |')
  lines += ['', '## Pair validation', '']
  for c in checks:
    lines.append(f"- {c['group']}: {'paired' if c['paired'] else 'not paired'}" + (f"; mismatches: {', '.join(c['mismatches'])}" if c.get('mismatches') else ''))
  lines += ['', '## Flat stand load distribution', '',
            '| Robot | Front Fz fraction | Rear Fz fraction | Mean CoM-root world xyz (m) | Mean CoM-root body xyz (m) | Samples |',
            '|---|---:|---:|---|---|---:|']
  for row in stand_rows:
    world = row['com_relative_world_mean_m']
    body = row['com_relative_body_mean_m']
    fmt_xyz = lambda value: '—' if value is None else '/'.join(fmt(x, 4) for x in value)
    lines.append(f"| {row['robot']} | {fmt(row['front_vertical_force_fraction'],4)} | {fmt(row['rear_vertical_force_fraction'],4)} | {fmt_xyz(world)} | {fmt_xyz(body)} | {row['valid_samples']}" + ('' if row['definitive'] else ' (diagnostic)') + ' |')
  lines += ['', 'Command achievement must be read independently from survival. For example, a high survival fraction with translation projection near zero means the robot remained upright while failing to perform the requested translation.', '', '## Artifacts', '', '- `comparison.csv`: one row per robot, group, and command.', '- `stand_load_distribution.csv`: flat stand front/rear load and CoM offsets.', '- `comparison.json`: paired configuration checks and structured results.', '- Each group is paired only when the recorded evaluation settings match exactly. Checkpoint paths and hashes are recorded for provenance; the policies are intentionally different.', '']
  (out / 'COMPARISON.md').write_text('\n'.join(lines))
  try:
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    eligible = {(r['group'], r['case']) for r in records if r['robot'] == 'loaded' and r['definitive'] and r['translation_achievement_projection_ratio'] is not None}
    keys = sorted(eligible)
    if keys:
      labels = [f'{g}\n{c}' for g, c in keys]
      x = np.arange(len(keys)); width = .38
      fig, ax = plt.subplots(figsize=(max(10, len(keys) * .48), 5))
      for offset, robot, color in ((-width/2, 'loaded', '#356b9a'), (width/2, 'as2', '#d48435')):
        values = [next((r['translation_achievement_projection_ratio'] for r in records if r['robot'] == robot and r['group'] == g and r['case'] == c and r['definitive']), 0) or 0 for g, c in keys]
        ax.bar(x + offset, values, width, label=robot, color=color)
      ax.axhline(1, color='black', linewidth=.8, alpha=.5)
      ax.set_xticks(x, labels, rotation=65, ha='right', fontsize=7)
      ax.set_ylabel('Translation projection ratio (1 = command mean)')
      ax.set_title('Commanded translation achievement; warning-free groups only')
      ax.grid(axis='y', alpha=.2); ax.legend(); fig.tight_layout()
      fig.savefig(out / 'command_achievement.png', dpi=150); plt.close(fig)
  except ImportError:
    pass
  print(f'Wrote {out / "COMPARISON.md"} ({len(records)} rows)')


if __name__ == '__main__':
  main()
