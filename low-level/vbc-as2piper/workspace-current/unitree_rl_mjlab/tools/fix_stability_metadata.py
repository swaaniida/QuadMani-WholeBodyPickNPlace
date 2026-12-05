"""Correct evaluator metadata in completed result configs without changing trajectories."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
GROUPS = ('flat', 'flat_limits', 'rough', 'slope', 'stairs')
MODEL_XML = {
  'as2': ROOT / 'src/assets/robots/unitree_as2/xmls/as2.xml',
  'loaded': ROOT / 'src/assets/robots/unitree_as2/xmls/as2_piper_head.xml',
}


def model_mass(robot):
  xml = MODEL_XML[robot]
  source = re.sub(r'"(?=[A-Za-z_][\w]*=)', '" ', xml.read_text())
  root = ET.fromstring(source)
  return sum(float(node.get('mass')) for node in root.findall('.//body/inertial'))


def sha256(path):
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(block)
  return digest.hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path, help='One evaluation result root (all completed groups for one robot).')
  parser.add_argument('--robot', choices=('loaded', 'as2'), help='Required only if configs lack robot identity.')
  parser.add_argument('--overwrite', action='store_true', help='Allow replacing existing metadata correction outputs/backups.')
  args = parser.parse_args()
  result_root = args.root.resolve()
  configs = []
  identities = set()
  for group in GROUPS:
    path = result_root / group / 'config.json'
    if not path.is_file():
      continue
    config = json.loads(path.read_text())
    identity = config.get('robot') or args.robot or 'loaded'
    identities.add(identity)
    configs.append((group, path, config, identity))
  if not configs:
    raise SystemExit(f'No result configs found under {result_root}')
  if len(identities) != 1:
    raise SystemExit(f'Mixed or ambiguous robot identities in {result_root}: {sorted(identities)}')
  robot = identities.pop()
  if args.robot and args.robot != robot:
    raise SystemExit(f'--robot={args.robot} conflicts with config identity {robot}')
  expected_mass = model_mass(robot)
  correction_path = result_root / 'metadata_correction.json'
  existing_outputs = [correction_path] + [path.with_name('config_before_metadata_fix.json') for _, path, _, _ in configs]
  if not args.overwrite and any(path.exists() for path in existing_outputs):
    raise FileExistsError('Metadata correction artifacts already exist; pass --overwrite explicitly to replace them.')
  changed = []
  for group, path, config, identity in configs:
    old_mass = config.get('mass_kg')
    if old_mass is None:
      raise ValueError(f'{path}: missing original mass_kg')
    backup = path.with_name('config_before_metadata_fix.json')
    backup.write_text(json.dumps(config, indent=2) + '\n')
    config['scene_body_mass_sum_including_static_terrain_kg'] = float(old_mass)
    config['mass_kg'] = expected_mass
    config['robot_mass_kg'] = expected_mass
    if identity == 'as2':
      config['payload'] = None
    path.write_text(json.dumps(config, indent=2) + '\n')
    changed.append({'group': group, 'config': str(path), 'backup': str(backup),
                    'old_mass_kg': old_mass, 'new_robot_mass_kg': expected_mass,
                    'scene_body_mass_sum_including_static_terrain_kg': float(old_mass),
                    'inferred_static_scene_body_mass_kg': float(old_mass) - expected_mass,
                    'payload_cleared': identity == 'as2'})
  record = {
    'created_utc': datetime.now(timezone.utc).isoformat(), 'robot': robot,
    'robot_mass_source_xml': str(MODEL_XML[robot]),
    'robot_mass_source_xml_sha256': sha256(MODEL_XML[robot]),
    'corrected_robot_mass_kg': expected_mass,
    'rationale': 'Prior mass_kg used model.body_mass.sum(), which includes static generated terrain bodies for non-flat groups. mass_kg now means robot-only mass; scene_body_mass_sum_including_static_terrain_kg preserves the previous total. Trajectory data and physics are unchanged.',
    'groups': changed,
  }
  correction_path.write_text(json.dumps(record, indent=2) + '\n')
  for path in [correction_path] + [item[1].with_name('config_before_metadata_fix.json') for item in configs]:
    path.chmod(0o664)
  print(f'Corrected metadata for {len(changed)} groups: robot={robot}, mass={expected_mass:.12f} kg')


if __name__ == '__main__':
  main()
