"""VBC runner plus full-state checkpoints and a JSONL metric log. PPO updates are inherited unchanged."""
import json, os, random
from pathlib import Path
import numpy as np
import torch
import wandb
from legged_gym.envs.manip_loco.as2_rebot_config import HW
from . import mirror
from rsl_rl.runners.on_policy_runner import OnPolicyRunner


class Runner(OnPolicyRunner):
    def __init__(self, env, train_cfg, *args, **kwargs):
        super().__init__(env, train_cfg, *args, **kwargs)
        self.over_share = self.over_skipped = 0      # iterations in a row, see guard_report
        self.options = None                          # set by train(), stored in every checkpoint for the evaluation
        mirror.check(env.cfg); self.alg.mirror = mirror; self.alg.mirror_loss_coef = train_cfg['runner'].get('mirror_loss_coef', 0.)
        assert train_cfg['runner'].get('adv_norm', 'joint') in ('joint', 'each'); self.alg.storage.norm_each = train_cfg['runner'].get('adv_norm') == 'each'
        self.alg.arm_loss = bool(train_cfg['runner'].get('arm_loss', True))     # runs started earlier have no such option

    def log(self, locs, *args, **kwargs):
        values = self.env.meter.summary()
        if values:
            floor = self.env.floor_goal
            values['Goal/floor_draw_share'] = float(floor.float().mean())
            # About 1 when every foot contact is reported; earlier PiPER runs on rough ground recorded 0.47.
            values['Force/support_ratio'] = sum(values['Force/%s_mean_N' % leg] for leg in ('FL', 'FR', 'RL', 'RR')) / (HW['mass_kg'] * 9.81)
            values['Loss/mirror'] = self.alg.mean_mirror_loss; values.update(self.alg.update_stats)
            guard, problem = self.guard_report(locs['it']); values.update(guard)
            wandb.log(values, step=locs['it'], commit=False)
            row = {'iteration': locs['it'], **values,
                   'Train/mean_reward': float(np.mean(locs['rewbuffer'])) if locs['rewbuffer'] else None,
                   'Train/mean_episode_length': float(np.mean(locs['lenbuffer'])) if locs['lenbuffer'] else None,
                   'Perf/seconds': locs['collection_time'] + locs['learn_time'],
                   'Perf/gpu_reserved_GB': torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else 0.}
            with (Path(self.log_dir) / 'metrics.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
        self.env.meter.clear()
        super().log(locs, *args, **kwargs)
        if values and problem: raise RuntimeError(problem)      # after logging, so the last numbers are visible

    def guard_report(self, it):
        """Metrics of state_guard.py and of skipped PPO minibatches since the last iteration, and the reason to stop, if any."""
        guard, alg, limit = self.env.guard, self.alg, self.env.cfg.guard
        share = guard.count / max(guard.steps * self.env.num_envs, 1); skipped = alg.skipped_minibatches / max(alg.minibatches, 1)
        values = {'Guard/invalid_robot_steps': guard.count, 'Guard/invalid_share': share, 'Guard/stuck_robots': guard.stuck,
                  'Guard/skipped_minibatches': alg.skipped_minibatches}
        values.update({'Guard/reason_' + k: v for k, v in guard.reasons.items()})
        if guard.events and self.log_dir:
            with (Path(self.log_dir) / 'guard.jsonl').open('a') as f: f.writelines(json.dumps(dict(iteration=it, **e)) + '\n' for e in guard.events)
            print('GUARD iteration %d: %d robot steps with a broken state %s, %d stuck robots' % (it, guard.count, guard.reasons, guard.stuck), flush=True)
        if alg.skipped_minibatches: print('GUARD iteration %d: %d of %d minibatches skipped, loss or gradient not finite' % (it, alg.skipped_minibatches, alg.minibatches), flush=True)
        self.over_share = self.over_share + 1 if share > limit.max_share else 0; self.over_skipped = self.over_skipped + 1 if skipped >= .5 else 0
        problem = None
        if share > limit.max_share_once or self.over_share >= limit.max_iterations:
            problem = 'Too many robots with a broken simulation state: %.3f%% of robot steps in iteration %d, above %.3f%% for %d iterations. See guard.jsonl.' % (100 * share, it, 100 * limit.max_share, self.over_share)
        elif self.over_skipped >= 3: problem = 'At least half of the PPO minibatches had a loss or gradient that is not finite, 3 iterations in a row (last: %d)' % it
        guard.clear(); alg.skipped_minibatches = alg.minibatches = 0
        return values, problem

    def save(self, path, it, infos=None):
        alg, env = self.alg, self.env
        state = dict(model_state_dict=alg.actor_critic.state_dict(), optimizer_state_dict=alg.optimizer.state_dict(),
                     history_optimizer_state_dict=alg.hist_encoder_optimizer.state_dict(), iter=it, algorithm_counter=alg.counter,
                     global_steps=env.global_steps, common_step_counter=env.common_step_counter, tot_timesteps=self.tot_timesteps,
                     tot_time=self.tot_time, python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], infos=infos, options=self.options)
        # Write then rename, so a power loss cannot leave a truncated latest checkpoint.
        torch.save(state, path + '.tmp'); os.replace(path + '.tmp', path)

    def add_critic_state(self, d):
        """Lets a run with critic_state start from a checkpoint without it: the new weights start at zero, as in a new run."""
        name = 'critic.state_weight'; names = [n for n, _ in self.alg.actor_critic.named_parameters()]
        if name not in names or name in d['model_state_dict']: return
        d['model_state_dict'][name] = torch.zeros_like(self.alg.actor_critic.critic.state_weight)
        if 'optimizer_state_dict' in d:                # Adam numbers its parameters, so the ones after the new one move up by one
            at, saved = names.index(name), d['optimizer_state_dict']; assert len(saved['param_groups']) == 1 and len(saved['param_groups'][0]['params']) == len(names) - 1
            saved['state'] = {k + (k >= at): v for k, v in saved['state'].items()}; saved['param_groups'][0]['params'] = list(range(len(names)))
        print('Critic state inputs added; their weights start at zero', flush=True)

    def load(self, path, load_optimizer=True):
        d = torch.load(path, map_location=self.device)
        self.add_critic_state(d)
        self.alg.actor_critic.load_state_dict(d['model_state_dict'], strict=True)
        if 'algorithm_counter' not in d:            # model-only warm start from an earlier VBC-format checkpoint
            self.alg.counter = self.current_learning_iteration = d['iter']; self.env.global_steps = d['iter'] * self.num_steps_per_env
            return d.get('infos')
        self.alg.optimizer.load_state_dict(d['optimizer_state_dict'])
        self.alg.hist_encoder_optimizer.load_state_dict(d['history_optimizer_state_dict'])
        for group in self.alg.optimizer.param_groups: group['lr'] = self.alg.learning_rate      # the saved state holds the earlier rate
        self.alg.counter = self.current_learning_iteration = d['algorithm_counter']
        self.env.global_steps = d['global_steps']; self.env.common_step_counter = d['common_step_counter']
        self.tot_timesteps, self.tot_time = d['tot_timesteps'], d['tot_time']
        metrics = Path(self.log_dir or '.') / 'metrics.jsonl'
        if metrics.is_file():                       # drop rows newer than the checkpoint; they are trained again
            rows = [x for x in metrics.read_text().splitlines() if json.loads(x)['iteration'] < d['algorithm_counter']]
            metrics.write_text(''.join(x + '\n' for x in rows))
        random.setstate(d['python_rng']); np.random.set_state(d['numpy_rng']); torch.set_rng_state(d['torch_rng'].cpu())
        if torch.cuda.is_available() and len(d['cuda_rng']) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([x.cpu() for x in d['cuda_rng']])
        return d.get('infos')
