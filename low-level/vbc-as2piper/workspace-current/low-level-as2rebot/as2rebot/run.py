"""AS2 + reBot low-level training entry point. Nothing is trained unless --mode train is given."""
import argparse, hashlib, json, os, re
from datetime import datetime
from pathlib import Path
import isaacgym
from isaacgym import gymapi, gymutil
import numpy as np
import torch
import legged_gym.envs
from legged_gym.utils.helpers import class_to_dict, set_seed
from rsl_rl.modules import ActorCritic
from .configs import PRESETS, canonical, configs, options, preset_differences, serial
from .meter import MeteredEnvironment
from .runner import HW, Runner

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'runs'

def make_env(cfg, seed, device):
    set_seed(seed)
    params = gymapi.SimParams()
    params.dt = cfg.sim.dt; params.up_axis = gymapi.UP_AXIS_Z; params.gravity = gymapi.Vec3(0, 0, -9.81)
    gpu = device.startswith('cuda')
    params.use_gpu_pipeline = gpu; params.physx.use_gpu = gpu
    gymutil.parse_sim_config(class_to_dict(cfg.sim), params)
    if not gpu:
        params.physx.num_threads = 1             # more CPU threads report zero foot contact force
        torch.set_num_threads(1)
    return MeteredEnvironment(cfg, params, gymapi.SIM_PHYSX, device, True)

def build_model(train, device):
    return ActorCritic(67, 67, 18, **class_to_dict(train.policy), num_priv=18, num_hist=10, num_prop=67).to(device)

def source_hashes():
    files = [p for d in ('legged_gym', 'rsl_rl_local', 'as2rebot', 'resources') for p in (ROOT / d).rglob('*') if p.suffix in ('.py', '.urdf')]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files + [ROOT / 'hardware.json'])}

def latest(directory):
    found = [(int(re.fullmatch(r'model_(\d+)\.pt', p.name).group(1)), p) for p in Path(directory).glob('model_*.pt') if re.fullmatch(r'model_(\d+)\.pt', p.name)]
    assert found, 'No checkpoint in ' + str(directory)
    return max(found)[1]

def first_iteration(path):
    d = torch.load(path, map_location='cpu'); return d.get('algorithm_counter', d['iter'])

def train(args):
    import wandb
    if args.resume:                                  # continue the same run after an interruption
        path = Path(args.resume).resolve(); manifest = json.loads((path / 'manifest.json').read_text())
        opt, seed, start = manifest['options'], manifest['seed'], latest(path)
        changed = [k for k, v in source_hashes().items() if manifest['source_sha256'].get(k) != v]
        assert not changed or args.allow_source_change, 'Source changed since this run started: ' + ', '.join(changed)
    else:
        opt = options(args.preset, vars(args)); seed = args.seed
        path = RUNS / (args.name or '%s_seed%d_%s' % (args.preset, seed, datetime.now().strftime('%Y%m%d_%H%M%S')))
        path.mkdir(parents=True, exist_ok=False)
        start = Path(args.init_checkpoint).resolve() if args.init_checkpoint else None
        env_cfg, train_cfg = configs(opt, seed)
        manifest = dict(preset=args.preset, options=opt, seed=seed, init_checkpoint=str(start) if start else None, wandb_id=wandb.util.generate_id(),
                        env=json.loads(canonical(class_to_dict(env_cfg))), train=json.loads(canonical(class_to_dict(train_cfg))), source_sha256=source_hashes())
        manifest['first_iteration'] = first_iteration(start) if start else 0
        (path / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=serial) + '\n')
    wandb.init(project=args.project, name=path.name, id=manifest['wandb_id'], resume='allow', dir=str(path), mode=args.wandb,
               config={k: v for k, v in manifest.items() if k != 'source_sha256'})
    env_cfg, train_cfg = configs(opt, seed)
    env = make_env(env_cfg, seed, args.device)
    set_seed(seed)                                   # identical initial weights in every preset
    runner = Runner(env, class_to_dict(train_cfg), log_dir=str(path), device=args.device); runner.options = dict(opt); env.meter.clear()
    if start: runner.load(str(start))
    remaining = manifest['first_iteration'] + int(opt['iterations']) - runner.current_learning_iteration
    assert remaining > 0, 'Run is already complete'
    print('RUN', path, 'from iteration', runner.current_learning_iteration, 'for', remaining, flush=True)
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)
    wandb.finish(); print('DONE', path, flush=True)

def check(args):
    """Fast self-test: preset isolation, dimensions, load share, reward definitions."""
    for name in PRESETS: print('preset', name, preset_differences(name))
    assert [d[0] for d in preset_differences('A1')] == ['/rewards/max_contact_force']
    assert {d[0] for d in preset_differences('A2')} == {'/rewards/scales/tracking_lin_vel_max', '/rewards/scales/tracking_lin_vel_sym'}
    assert [d[0] for d in preset_differences('A3')] == ['/rewards/scales/stand_feet_height']
    assert {d[0] for d in preset_differences('A4')} == {'/rewards/floor_posture_slack', '/rewards/floor_height_slack'}
    lift = {'/rewards/scales/stand_feet_lift'}; base = {d[0] for d in preset_differences('C')}
    assert {d[0] for d in preset_differences('L')} == base | lift and {d[0] for d in preset_differences('D')} == base | lift
    assert {d[0] for d in preset_differences('G')} - {d[0] for d in preset_differences('E')} == {'/goal_ee/floor_fraction'}
    assert {d[0] for d in preset_differences('P')} == base | {'/rewards/scales/pitch_excess'}
    assert {d[0].split('/')[-1] for d in preset_differences('V')} == {'tracking_lin_vel_max', 'tracking_lin_vel_sym', 'arm_limit', 'pitch_excess', 'pitch_free', 'stand_no_contact',
                                                                    'feet_contact_forces', 'feet_jerk', 'arm_ik', 'max_iterations'}
    opt = options(args.preset, vars(args)); opt['num_envs'] = args.num_envs or (400 if opt['terrain'] != 'flat' else 16)
    cfg, train_cfg = configs(opt, args.seed)
    env = make_env(cfg, args.seed, args.device); env.meter.verify = True
    assert env.obs_buf.shape[-1] == 755 and env.num_dofs == 20
    env._resample_commands = lambda ids: None; env.commands[:] = 0; env.reset(); env.commands[:] = 0
    weight = env.contact_forces.new_tensor(HW['mass_kg'] * 9.81); total = []
    for i in range(200 if opt['terrain'] == 'flat' else 100):
        env.commands[:] = 0; env.step(torch.zeros(env.num_envs, 18, device=env.device))
        if i >= 50: total.append(env.contact_forces[:, env.feet_indices].norm(dim=-1).clone())
    force = torch.stack(total).mean(0); support = force.sum(1) / weight; failures = env.meter.summary()['Reset/failures']
    print('stand: feet N', force.mean(0).cpu().numpy().round(0), 'front share %.2f' % float(force[:, :2].sum() / force.sum()), 'height %.3f' % float((env.root_states[:, 2] - env._termination_ground_height()).mean()),
          'support ratio %.2f' % float(support.mean()), 'robots below half weight %d of %d' % (int((support < .5).sum()), env.num_envs), 'failures', failures)
    # Averaged over time, so a single dropped contact report does not fail the test.
    # On rough ground the GPU still misses a few forces (heightfield, 512 robots: 0.87, 6% below half); contact flags also use the foot sensor.
    low, share = (.9, .01) if opt['terrain'] == 'flat' else (.8, .1)
    assert support.mean() > low and (support < .5).float().mean() < share, 'Robots without ground contact'
    # Stiff legs without a policy: on bumps of 7-10 cm about 2% roll over, on the VBC trimesh as well (CPU, 400 robots).
    allowed = .04 if opt['terrain'] in ('rough', 'vbc') else .01
    assert failures <= allowed * env.num_envs, 'Robots fall while standing'
    # Reward definitions at prescribed speeds and foot heights.
    r = env.reward_container; env.commands[:] = 0; env.commands[:, 0] = .4
    speeds = torch.linspace(-.2, .8, env.num_envs, device=env.device); env.base_lin_vel[:, 0] = speeds
    old, new = r._reward_tracking_lin_vel_max()[0], r._reward_tracking_lin_vel_sym()[0]
    assert torch.allclose(new, 1 - (speeds - .4).abs() / .4, atol=1e-3) and torch.allclose(old, torch.clamp(speeds, max=.4) / .4, atol=1e-3)
    assert (r._reward_stand_feet_height()[0] == 0).all()
    print('SELF-TEST OK', args.device)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['check', 'train', 'evaluate'], default='check')
    p.add_argument('--preset', choices=list(PRESETS), default='B0'); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default=os.environ.get('AS2REBOT_DEVICE', 'cuda:0')); p.add_argument('--name'); p.add_argument('--project', default='as2rebot-low')
    p.add_argument('--wandb', choices=['online', 'offline', 'disabled'], default='offline')
    p.add_argument('--resume', help='run folder to continue'); p.add_argument('--allow-source-change', action='store_true')
    p.add_argument('--init-checkpoint', help='start a new run from this checkpoint')
    for name, kind in (('force', float), ('velocity', str), ('stand-feet', float), ('lift', float), ('pitch', float), ('crouch', int), ('floor', float), ('terrain', str), ('payload', float), ('orientation', float), ('arm-ik', str), ('phase', int), ('mirror', float), ('slip', float), ('stand-contact', float), ('pitch-free', float), ('impact', float), ('jerk', float), ('arm-ramp', int), ('iterations', int), ('num-envs', int)):
        p.add_argument('--' + name, type=kind)
    p.add_argument('--checkpoint', nargs='+', help='evaluate: model files or run folders'); p.add_argument('--eval-terrain', choices=['flat', 'mixed'], default='flat')
    p.add_argument('--eval-payload', type=float, default=0.); p.add_argument('--seconds', type=float, default=12.); p.add_argument('--push', action='store_true')
    p.add_argument('--delay', type=int, choices=[0, 1], default=1, help='evaluate: action delay in policy steps, the same for every checkpoint')
    p.add_argument('--leg-box', choices=['body', 'yaw'], help='frame of the goal rejection box around the front feet')
    p.add_argument('--arm-limit', type=float, help='reward scale, e.g. -2')
    p.add_argument('--arm-loss', type=int, choices=[0, 1], help='0: no PPO loss on the arm outputs, which never reach the robot')
    p.add_argument('--mixing', type=float, help='final share of the arm advantage in the leg update; 0: legs learn from the leg reward only')
    p.add_argument('--lam', type=float, help='GAE lambda; higher relies less on the critic'); p.add_argument('--gamma', type=float, help='discount')
    p.add_argument('--steps', type=int, help='policy steps per iteration'); p.add_argument('--adv-norm', choices=['joint', 'each'])
    p.add_argument('--pitch-ref', type=float, help='wanted forward lean for floor goals [deg], e.g. 10')
    p.add_argument('--critic-state', type=int, choices=(0, 1), help='1: also give the value function simulator state; the policy inputs do not change')
    p.add_argument('--pitch-stiff', type=float, help='make the pitch cost grow with the square of the error; same cost as before at this error [deg], e.g. 5; 0: off')
    p.add_argument('--pitch-ref-far', type=float, help='the same for floor goals at least .55 m ahead [deg], e.g. 14; 0: same at every distance')
    p.add_argument('--delay-from', type=int, help='iteration from which actions arrive one policy step late; default 10000 (VBC)')
    p.add_argument('--arm-drive', choices=['vbc', 'mit'], help='arm motor gains: vbc 400/40, or gains that the DM motors accept'); p.add_argument('--wrist-camera', type=int, choices=[0, 1]); p.add_argument('--leg-friction', type=float, help='largest Coulomb friction of a leg joint [Nm], e.g. 1')
    p.add_argument('--yaw-weight', type=float, help='scale of the yaw rate tracking reward, e.g. 2; default 0.5 (VBC)')
    p.add_argument('--yaw-avg', type=float, help='reward scale for the size of the mean yaw rate error over the last .5 s, e.g. -0.5; 0: off')
    p.add_argument('--lr', type=float, help='PPO learning rate, e.g. 1e-4')
    args = p.parse_args()
    if args.mode == 'evaluate':
        from .evaluate import evaluate
        return evaluate(args)
    {'check': check, 'train': train}[args.mode](args)

if __name__ == '__main__': main()
