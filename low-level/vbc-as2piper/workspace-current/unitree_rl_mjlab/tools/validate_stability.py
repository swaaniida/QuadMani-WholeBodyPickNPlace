"""Read-only validation of saved stability results; writes only validation/provenance JSON."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('flat', 'flat_limits', 'rough', 'slope', 'stairs')
EXPECTED_MASS = {'loaded': 23.32806408133, 'as2': 17.64}
FINITE_ARRAYS = ('qpos', 'vel_b', 'omega_b', 'force', 'torque', 'com_relative')
SOURCE_FILES = (
  'scripts/evaluate_headpiper.py', 'scripts/render_stability.py',
  'scripts/as2_gui.py', 'scripts/as2_gui_assets.py',
  'tools/write_stability_report.py', 'tools/compare_stability.py',
  'tools/fix_stability_metadata.py', 'tools/validate_stability.py',
  'src/assets/robots/unitree_as2/xmls/as2.xml',
  'src/assets/robots/unitree_as2/xmls/as2_piper_head.xml',
)


def sha256(path):
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def warning_count(root, group):
  name = {'flat': 'evaluation.log', 'flat_limits': 'evaluation_limits.log'}.get(
    group, f'evaluation_{group}.log')
  path = root / name
  return path.read_text(errors='replace').count('Warning: opt.ccd_iterations') if path.is_file() else None


def validate_video(path, folder, config, arrays, case_names):
  manifest_path = folder / 'render_manifest.json'
  manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
  entry = next((x for x in manifest['videos'] if x['video'] == path.name), None) if manifest else None
  case = path.stem
  if case not in case_names:
    return {'file': path.name, 'passed': False, 'error': 'video filename is not a recorded case'}
  ci = case_names.index(case)
  base = ci * int(config['repeats'])
  if entry:
    trial = base + int(entry['trial'])
    stride = int(manifest.get('stride', 4))
  else:
    trial = next((j for j in range(base, base + int(config['repeats'])) if arrays['done'][:, j].any()), base)
    stride = 4
  failures = np.flatnonzero(arrays['done'][:, trial])
  end = int(failures[0]) if len(failures) else len(arrays['time'])
  fps = 1.0 / (float(config['step_dt']) * stride)
  expected_frames = len(range(0, end, stride)) + (int(fps) if len(failures) else 0)
  result = {'file': path.name, 'trial': trial - base, 'expected_fps': fps,
            'expected_frames': expected_frames, 'recorded_failure': bool(len(failures))}
  try:
    reader = imageio.get_reader(path)
    try:
      metadata = reader.get_meta_data()
      frame_count = sum(1 for _ in reader)
    finally:
      reader.close()
  except Exception as exc:
    return {**result, 'passed': False, 'error': f'decode failed: {type(exc).__name__}: {exc}'}
  actual_fps = metadata.get('fps')
  fps_ok = actual_fps is not None and abs(float(actual_fps) - fps) <= max(0.01, fps * 0.01)
  frames_ok = frame_count == expected_frames
  return {**result, 'actual_fps': actual_fps, 'actual_frames': frame_count,
          'fps_passed': bool(fps_ok), 'frame_count_passed': bool(frames_ok),
          'passed': bool(fps_ok and frames_ok)}


def validate_group(root, group):
  folder = root / group
  required = [folder / x for x in ('config.json', 'summary.json', 'trials.csv', 'trajectories.npz')]
  if not all(p.is_file() for p in required):
    return {'group': group, 'completed': False, 'passed': False,
            'missing': [str(p) for p in required if not p.is_file()]}
  config = json.loads(required[0].read_text())
  robot = config.get('robot', 'loaded')
  with np.load(folder / 'trajectories.npz', allow_pickle=False) as source:
    arrays = {key: source[key] for key in source.files}
  trials = list(csv.DictReader(required[2].open()))
  summary = json.loads(required[1].read_text())
  case_count = len(config['cases'])
  expected_trials = int(config['repeats']) * case_count
  checks = {}
  checks['repeat_count_is_8'] = int(config['repeats']) == 8
  checks['trial_csv_count'] = len(trials) == expected_trials
  checks['summary_case_count'] = len(summary) == case_count
  checks['stored_trial_dimensions'] = all(key in arrays and arrays[key].shape[1] == expected_trials
                                          for key in ('valid', 'done', 'qpos', 'force'))
  checks['all_numeric_arrays_finite'] = all(key in arrays and bool(np.isfinite(arrays[key]).all())
                                            for key in FINITE_ARRAYS)
  checks['duration_matches_steps'] = abs(len(arrays['time']) * float(config['step_dt']) - float(config['seconds'])) <= float(config['step_dt']) + 1e-9
  no_post_done = True
  for trial in range(min(expected_trials, arrays['done'].shape[1])):
    ended = np.flatnonzero(arrays['done'][:, trial])
    if len(ended) and arrays['valid'][ended[0]:, trial].any():
      no_post_done = False
      break
  checks['no_valid_samples_at_or_after_first_done'] = no_post_done
  saved_hash = config.get('checkpoint_sha256')
  checkpoint = Path(config.get('checkpoint', '')).expanduser()
  checkpoint_exists = checkpoint.is_file()
  checks['checkpoint_sha256_matches'] = bool(checkpoint_exists and saved_hash and sha256(checkpoint) == saved_hash)
  expected_mass = EXPECTED_MASS.get(robot)
  stored_mass = config.get('robot_mass_kg', config.get('mass_kg'))
  checks['robot_mass_matches_reference'] = bool(expected_mass is not None and stored_mass is not None
                                                and abs(float(stored_mass) - expected_mass) <= 1e-6)
  checks['as2_payload_is_none'] = robot != 'as2' or config.get('payload') is None
  zforce_check = None
  if group == 'flat':
    names = [case[0] for case in config['cases']]
    if 'stand' in names and 'force' in arrays:
      ci = names.index('stand')
      sl = slice(ci * int(config['repeats']), (ci + 1) * int(config['repeats']))
      active = arrays['valid'][:, sl] & (arrays['time'][:, None] >= config.get('measurement_start_seconds', 4))
      fz = np.abs(arrays['force'][:, sl, :, 2]).sum(axis=-1)
      mean_fz = float(fz[active].mean()) if active.any() else None
      weight = float(stored_mass) * 9.81 if stored_mass is not None else None
      relative_error = abs(mean_fz - weight) / weight if mean_fz is not None and weight else None
      zforce_check = {'mean_sum_abs_fz_N': mean_fz, 'model_weight_N': weight,
                      'relative_error': relative_error, 'tolerance': 0.01,
                      'passed': relative_error is not None and relative_error <= 0.01,
                      'samples': int(active.sum())}
  warning_count_value = warning_count(root, group)
  case_names = [case[0] for case in config['cases']]
  videos = [validate_video(path, folder, config, arrays, case_names)
            for path in sorted(folder.glob('*.mp4'))]
  all_checks = all(checks.values()) and (zforce_check is None or zforce_check['passed']) and all(v['passed'] for v in videos)
  return {'group': group, 'completed': True, 'robot': robot,
          'trials': expected_trials, 'expected_trials': expected_trials,
          'steps': len(arrays['time']), 'finite_arrays': list(FINITE_ARRAYS),
          'checks': checks, 'flat_stand_vertical_force': zforce_check,
          'ccd_warnings': warning_count_value, 'videos': videos, 'passed': all_checks}


def versions():
  packages = ('mujoco', 'mujoco-warp', 'warp-lang', 'torch', 'mjlab', 'numpy', 'imageio')
  found = {}
  for package in packages:
    try:
      found[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
      found[package] = None
  return found


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path)
  parser.add_argument('--overwrite', action='store_true',
                      help='Explicitly replace existing validation.json/provenance.json outputs.')
  args = parser.parse_args()
  result_root = args.root.resolve()
  validation_path, provenance_path = result_root / 'validation.json', result_root / 'provenance.json'
  if not args.overwrite and (validation_path.exists() or provenance_path.exists()):
    raise FileExistsError('Validation/provenance already exists; pass --overwrite explicitly to replace it.')
  reports = [validate_group(result_root, group) for group in GROUPS]
  robot_values = sorted(set(x.get('robot') for x in reports if x.get('robot')))
  source_hashes = {name: sha256(ROOT / name) if (ROOT / name).is_file() else None for name in SOURCE_FILES}
  try:
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
  except Exception:
    revision = None
  provenance = {'python': sys.version, 'platform': platform.platform(), 'versions': versions(),
                'git_revision': revision, 'source_sha256': source_hashes,
                'robot_identities': robot_values,
                'checkpoint_sha256': {x['group']: json.loads((result_root / x['group'] / 'config.json').read_text()).get('checkpoint_sha256')
                                      for x in reports if x.get('completed')}}
  validation = {'root': str(result_root), 'complete': all(x.get('completed') for x in reports),
                'passed': all(x.get('passed', False) for x in reports), 'groups': reports}
  validation_path.write_text(json.dumps(validation, indent=2) + '\n')
  provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
  validation_path.chmod(0o664); provenance_path.chmod(0o664)
  print(json.dumps({'complete': validation['complete'], 'passed': validation['passed'],
                    'groups': {x['group']: x.get('passed', False) for x in reports}}, indent=2))
  if not validation['complete'] or not validation['passed']:
    raise SystemExit(1)


if __name__ == '__main__':
  main()
