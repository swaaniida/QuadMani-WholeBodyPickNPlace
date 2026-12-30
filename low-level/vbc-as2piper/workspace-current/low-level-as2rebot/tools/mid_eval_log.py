"""Upload mid-run evaluation files to W&B as scalars: one run 'mideval_<run>_delay<d>' per training run and delay.
Usage: python3 tools/mid_eval_log.py runs/mid/<run>/eval_model_<n>_flat_0kg_delay<d>.json ..."""
import json, os, re, sys
from pathlib import Path
import wandb

def flat(report):
    row = {'iteration': int(report['iteration'])}
    for case, r in report['results'].items():
        for key, value in r.items():
            if key == 'contact_pct': row.update({'%s/contact_%s' % (case, leg): v for leg, v in zip(('FL', 'FR', 'RL', 'RR'), value)})
            else: row['%s/%s' % (case, key)] = value
    return row

def run_name(path, report):
    """<run>_delay<d>, plus what the file name says beyond the standard test, so different tests never share one W&B run."""
    terrain, kg, extra = re.fullmatch(r'eval_model_\d+_([a-z]+)_(.+)kg_delay\d+(.*)', path.stem).groups()
    return '%s_delay%d%s%s' % (path.parent.name, report['action_delay_steps'], '' if (terrain, kg) == ('flat', '0') else '_%s_%skg' % (terrain, kg), extra)

if __name__ == '__main__':
    for item in sys.argv[1:]:
        path = Path(item).resolve(); report = json.loads(path.read_text()); name = run_name(path, report)
        run = wandb.init(project=os.environ.get('WANDB_PROJECT', 'as2rebot-low'), name='mideval_' + name, id='mideval-' + name, resume='allow', job_type='mideval', dir=str(path.parent))
        run.config.update({k: report.get(k) for k in ('arm_ik', 'arm_ik_source')}, allow_val_change=True)
        wandb.log(flat(report)); run.finish()
        print('uploaded', path.name, 'to', run.name)
