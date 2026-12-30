"""The evaluation uses the arm mode of the training run, says so, and tools/mid_eval.sh looks for the file name it writes."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace as Args
import isaacgym
import legged_gym.envs
from legged_gym.utils.helpers import class_to_dict
from as2rebot.configs import canonical, configs, options
from as2rebot.evaluate import choose_arm_ik, keep_other_mode, result_path, setup_differences, training_setup
ROOT = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp()); ck = tmp / 'model_1000.pt'

# Order: argument, options saved in the checkpoint, manifest.json, vbc.
mode = lambda argument=None, **saved: choose_arm_ik(argument, *training_setup(ck, saved)[::2])
assert mode() == ('vbc', 'default') and mode('full') == ('full', 'argument')
opt = options('V'); cfg = configs(opt)[0]; assert opt['arm_ik'] == 'geometry'
manifest = dict(options=opt, env=json.loads(canonical(class_to_dict(cfg)))); (tmp / 'manifest.json').write_text(json.dumps(manifest))
assert mode() == ('geometry', 'manifest') and mode('vbc') == ('vbc', 'argument') and mode(options=dict(arm_ik='full')) == ('full', 'checkpoint')
old = dict(manifest, options={k: v for k, v in opt.items() if k != 'arm_ik'}); (tmp / 'manifest.json').write_text(json.dumps(old))
assert mode() == ('vbc', 'manifest')                     # the run is known and older than the option

# Differences: none for the settings an evaluation replaces on purpose, reported for robot and control settings.
def difference(change=None):
    trained = json.loads(json.dumps(manifest)); change and change(trained['env'])
    return [d[0] for d in setup_differences(trained, configs(options('B0', dict(arm_ik='geometry', num_envs=192)))[0])]
assert difference() == [], difference()
assert difference(lambda e: e['control'].update(action_scale=9.)) == ['/control/action_scale']
assert difference(lambda e: e['control'].update(arm_ik='vbc')) == ['/control/arm_ik']
assert difference(lambda e: e['control'].pop('arm_ik')) == []                 # not known when the run started
assert setup_differences(None, cfg) == []

# A plain name keeps meaning "mode of the run"; an earlier file made with another mode is kept.
args = lambda **k: Args(**{**dict(eval_terrain='flat', eval_payload=0., delay=1, push=False, arm_ik=None), **k})
plain = result_path(ck, args()); assert plain.name == 'eval_model_1000_flat_0kg_delay1.json'
plain.write_text(json.dumps(dict(arm_ik='vbc', x=1))); keep_other_mode(plain, 'vbc'); assert plain.is_file()
keep_other_mode(plain, 'geometry'); kept = result_path(ck, args(arm_ik='vbc')); assert not plain.exists() and json.loads(kept.read_text())['x'] == 1

# mid_eval.sh with a stand-in for run.sh that writes the file evaluate.py would write.
work = tmp / 'work'; (work / 'tools').mkdir(parents=True); (work / 'bin').mkdir()
shutil.copy(str(ROOT / 'tools/mid_eval.sh'), str(work / 'tools'))
for name, text in (('run.sh', 'echo "$@" >> calls; for a in "$@"; do last="$a"; done; dir=$(dirname "$last"); [ -f "$dir/manifest.json" ] || exit 1; echo {} > "$dir/$EXPECT"\n'), ('bin/nvidia-smi', 'echo 99999\n')):
    (work / name).write_text('#!/usr/bin/env bash\n' + text); (work / name).chmod(0o775)
for run in ('cmp_C_seed1', 'geo_long', 'other'):
    (work / 'runs' / run).mkdir(parents=True); (work / 'runs' / run / 'manifest.json').write_text('{}')
    for n in (0, 500, 1000): (work / 'runs' / run / ('model_%d.pt' % n)).write_text('')
def mid(expect, **env):
    shutil.rmtree(str(work / 'runs/mid'), ignore_errors=True); (work / 'calls').write_text('')
    r = subprocess.run(['bash', str(work / 'tools/mid_eval.sh')], env=dict(os.environ, ONCE='1', DELAYS='1', PYTHON='true', PATH='%s:%s' % (work / 'bin', os.environ['PATH']), EXPECT=expect, **env), stdout=subprocess.PIPE, universal_newlines=True, stdin=subprocess.DEVNULL)
    return r, sorted(p.parent.name + '/' + p.name for p in (work / 'runs/mid').glob('*/eval_*.json')), list((work / 'runs/mid').glob('*/failed_*'))
for extra, k in (('', {}), ('--arm-ik geometry', dict(arm_ik='geometry')), ('--push --arm-ik=vbc', dict(push=True, arm_ik='vbc')), ('--eval-payload 0.5 --eval-terrain mixed', dict(eval_payload=.5, eval_terrain='mixed')), ('--eval-payload 1.0', dict(eval_payload=1.))):
    name = result_path(ck, args(**k)).name; r, found, failed = mid(name, EVAL_ARGS=extra)
    assert found == ['cmp_C_seed1/' + name] and not failed, (extra, found, failed, r.stdout)
r, found, failed = mid(plain.name, RUN_NAMES='cmp_*_seed? geo_*'); assert [f.split('/')[0] for f in found] == ['cmp_C_seed1', 'geo_long'] and not failed, r.stdout
calls = len((work / 'calls').read_text().splitlines()); assert calls == 2
assert mid(plain.name, EVAL_ARGS='--delay 0')[0].returncode == 1

# W&B run names: unchanged for the standard test, separate for every other test.
sys.modules.setdefault('wandb', Args()); sys.path.insert(0, str(ROOT / 'tools')); from mid_eval_log import run_name
names = [run_name(Path('/runs/mid/cmp_C_seed1') / result_path(ck, args(**k)).name, dict(action_delay_steps=1)) for k in ({}, dict(arm_ik='vbc'), dict(eval_terrain='mixed', eval_payload=1.), dict(push=True))]
assert names == ['cmp_C_seed1_delay1', 'cmp_C_seed1_delay1_vbc', 'cmp_C_seed1_delay1_mixed_1kg', 'cmp_C_seed1_delay1_push'], names
shutil.rmtree(str(tmp)); print('EVAL MODE OK')
