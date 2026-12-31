"""Deterministic comparison of checkpoints: six speed commands x mid-air / floor EE goals, nominal robot."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from legged_gym.envs.manip_loco.manip_loco import euler_from_quat, orientation_error, rotation_vector
from .configs import canonical, configs, difference, options
from legged_gym.utils.helpers import class_to_dict

COMMANDS = {'stand': (0., 0.), 'forward_0.4': (.4, 0.), 'forward_0.8': (.8, 0.), 'backward_0.4': (-.4, 0.), 'turn_0.6': (0., .6), 'forward_turn': (.4, .6)}
AIR = [(.45, .5, 0.), (.60, .3, .6), (.60, .3, -.6), (.65, 0., 0.)]            # radius, elevation, yaw
FLOOR = [(.52, .05, 0.), (.65, .05, 0.), (.60, .05, .7), (.60, .05, -.7)]        # radius, height above ground, yaw

def goals(center_z):
    return [('air', r, e, y) for r, e, y in AIR] + [('floor', r, float(-np.arcsin((center_z - z) / r)), y) for r, z, y in FLOOR]

# Settings that the evaluation replaces on purpose (nominal robot, fixed goals and commands) or that only change rewards and sampling.
NOT_COMPARED = ('/seed', '/domain_rand/', '/terrain/', '/rewards/', '/commands/', '/goal_ee/ranges/', '/goal_ee/floor_fraction', '/goal_ee/leg_box',
                '/env/num_envs', '/env/episode_length_s', '/env/teleop_mode', '/env/random_start_phase', '/viewer/')

def training_setup(path, checkpoint):
    """(options, manifest or None, source) of the run that wrote this checkpoint. Options are None when nothing was recorded."""
    path = Path(path); file = path.parent / 'manifest.json'
    manifest = json.loads(file.read_text()) if file.is_file() else None
    if checkpoint.get('options'): return checkpoint['options'], manifest, 'checkpoint'
    if manifest and manifest.get('options'): return manifest['options'], manifest, 'manifest'
    return None, manifest, 'default'

def choose_arm_ik(argument, opt, source):
    """An explicit --arm-ik wins, then the mode of the training run. Runs from before the option existed used vbc."""
    if argument: return argument, 'argument'
    return (opt.get('arm_ik') or 'vbc', source) if opt else ('vbc', 'default')

def choose_hardware(args, opt):
    """Arm motor gains and wrist camera: an argument wins, then the training run, then the model used before these options existed."""
    return tuple((k, getattr(args, k) if getattr(args, k, None) is not None else (opt or {}).get(k, default)) for k, default in (('arm_drive', 'vbc'), ('wrist_camera', 0)))

def setup_differences(manifest, cfg):
    """Robot, control and observation settings that differ from the training run. Settings the run did not know yet are skipped."""
    trained = (manifest or {}).get('env')
    if not trained: return []
    def known(path):
        node = trained
        for key in path.strip('/').split('/'):
            if not isinstance(node, dict) or key not in node: return False
            node = node[key]
        return True
    now = json.loads(canonical(class_to_dict(cfg)))
    return [[p, a, b] for p, a, b in difference(trained, now) if known(p) and not p.startswith(NOT_COMPARED)]

def result_path(path, args):
    """The suffix names an arm mode only when it was asked for, so a plain name always means the mode of the training run."""
    return path.parent / ('eval_%s_%s_%gkg_delay%d%s.json' % (path.stem, args.eval_terrain, args.eval_payload, args.delay, ('_push' if args.push else '') + ('_' + args.arm_ik if args.arm_ik else '')))

def keep_other_mode(target, arm_ik):
    """A result written under the same name with another arm mode (before the mode was read from the run) is renamed, not overwritten."""
    if not target.is_file(): return
    old = json.loads(target.read_text()).get('arm_ik', 'vbc'); kept = target.with_name('%s_%s.json' % (target.stem, old))
    if old != arm_ik and not kept.exists():
        os.replace(str(target), str(kept)); print('EVAL NOTE: earlier result with arm_ik %s kept as %s' % (old, kept.name))

def evaluate(args):
    from .run import build_model, latest, make_env
    models = []
    for item in args.checkpoint:
        path = Path(item).resolve(); path = latest(path) if path.is_dir() else path
        models.append(path)
    setups = {}; groups = {}
    for path in models:
        d = torch.load(str(path), map_location='cpu'); opt, manifest, source = training_setup(path, d)
        arm_ik, origin = choose_arm_ik(args.arm_ik, opt, source); setups[path] = opt, manifest, arm_ik, origin; groups.setdefault((arm_ik, choose_hardware(args, opt)), []).append(path)
        if origin == 'default': print('EVAL WARNING: %s has no manifest.json and no saved options, arm_ik vbc is assumed. Give --arm-ik if it was trained otherwise.' % path)
    if len(groups) > 1:                              # one simulation has one arm mode, so each mode gets its own process
        for paths in groups.values():
            command = [sys.executable, '-m', 'as2rebot.run', '--mode', 'evaluate', '--seed', args.seed, '--device', args.device, '--eval-terrain', args.eval_terrain, '--eval-payload', args.eval_payload,
                       '--seconds', args.seconds, '--delay', args.delay] + ['--push'] * args.push + (['--arm-ik', args.arm_ik] if args.arm_ik else []) + sum([['--' + k.replace('_', '-'), getattr(args, k)] for k in ('arm_drive', 'wrist_camera') if getattr(args, k) is not None], []) + ['--checkpoint'] + paths
            sys.stdout.flush(); subprocess.run([str(x) for x in command], check=True)
        return
    arm_mode, hardware = next(iter(groups))
    repeat = 4; cases = [(c, g) for c in COMMANDS for g in range(8)]
    cfg, train = configs(options('B0', dict(num_envs=len(cases) * repeat, terrain=args.eval_terrain, arm_ik=arm_mode, **dict(hardware))), args.seed)
    for flag in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + flag, False)
    cfg.domain_rand.push_robots = args.push; cfg.domain_rand.push_interval_s = 2.5; cfg.env.episode_length_s = 10000; cfg.env.teleop_mode = True
    if args.eval_payload: cfg.domain_rand.randomize_gripper_mass = True; cfg.domain_rand.gripper_added_mass_range = [args.eval_payload] * 2
    if args.eval_terrain == 'mixed': cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10
    env = make_env(cfg, args.seed, args.device); dev = env.device
    G = goals(cfg.goal_ee.sphere_center.z_invariant_offset)
    command = torch.tensor([[COMMANDS[c][0], 0., COMMANDS[c][1]] for c, _ in cases], device=dev).repeat_interleave(repeat, 0)
    goal = torch.tensor([G[g][1:] for _, g in cases], device=dev, dtype=torch.float).repeat_interleave(repeat, 0)
    is_floor = np.repeat([G[g][0] == 'floor' for _, g in cases], repeat); names = np.repeat([c for c, _ in cases], repeat)
    env._resample_commands = lambda ids: env.commands.__setitem__(ids, command[ids])
    warm, ramp, steps = 1., 3., int(args.seconds / env.dt)
    pushes = []; push = env._push_robots; env._push_robots = lambda: (pushes.append(1), push())
    for path in models:
        pushes.clear()
        d = torch.load(str(path), map_location=dev); extra = d['model_state_dict'].get('critic.state_weight')      # the critic's own inputs, not used here
        train.policy.num_critic_state = 0 if extra is None else extra.size(0); model = build_model(train, dev); model.load_state_dict(d['model_state_dict'], strict=True); model.eval()
        torch.manual_seed(0); np.random.seed(0); env.reset(); env.global_steps = 10 ** 9 if args.delay else 0
        start = env.init_end_ee_sphere.expand(env.num_envs, 3); fell = torch.zeros(env.num_envs, dtype=torch.bool, device=dev); log = []
        with torch.no_grad():
            for i in range(steps):
                t = min(max((i * env.dt - warm) / ramp, 0.), 1.)
                env.commands[:] = command; env.curr_ee_goal_sphere[:] = start + t * (goal - start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
                env.step(model.act_inference(env.get_observations(), hist_encoding=True))
                fell |= env.reset_buf.bool()
                if i * env.dt >= warm + ramp + 1.:
                    f = env.contact_forces[:, env.feet_indices].norm(dim=-1); roll, pitch, _ = euler_from_quat(env.base_quat)
                    log.append(torch.cat([env.base_lin_vel[:, :1], env.base_ang_vel[:, 2:3], (env.curr_ee_goal_cart_world - env.ee_pos).norm(dim=-1, keepdim=True),
                                          (env.root_states[:, 2] - env._termination_ground_height())[:, None], pitch[:, None],
                                          rotation_vector(orientation_error(env.ee_goal_orn_quat, env.ee_orn)).norm(dim=-1, keepdim=True), f, env.base_lin_vel[:, 1:2]], 1).cpu())
        x = torch.stack(log).numpy(); fell = fell.cpu().numpy(); out = {}
        for c in COMMANDS:
            for kind in ('air', 'floor'):
                k = (names == c) & (is_floor == (kind == 'floor')); ok = k & ~fell; v = x[:, ok]; row = {'fall_pct': 100 * float(fell[k].mean())}
                if ok.any(): row.update(vx=float(v[..., 0].mean()), yaw=float(v[..., 1].mean()), ee_mm=1e3 * float(v[..., 2].mean()), ee_p95_mm=1e3 * float(np.quantile(v[..., 2], .95)), ee_deg=57.3 * float(v[..., 5].mean()),
                    height_m=float(v[..., 3].mean()), pitch_deg=57.3 * float(v[..., 4].mean()), contact_pct=[round(100 * float((v[..., 6 + j] > 2).mean())) for j in range(4)], force_p99_N=float(np.quantile(v[..., 6:10], .99)), vy=float(v[..., 10].mean()), vy_rms=float((v[..., 10] ** 2).mean() ** .5))
                out[c + '/' + kind] = row
        assert bool(pushes) == bool(args.push), 'Push test did not push'
        env.commands[:] = 0
        opt, manifest, _, origin = setups[path]; differs = setup_differences(manifest, cfg)
        steps_done = d.get('global_steps', d['iter'] * train.runner.num_steps_per_env)
        trained = dict(arm_ik=opt.get('arm_ik') or 'vbc', terrain=opt.get('terrain') or 'flat', payload_kg=[0., opt.get('payload')], action_delay_steps=cfg.env.action_delay if steps_done >= cfg.env.action_delay_warmup_steps else 0,
                       backward_commands=steps_done >= 5000 * 24) if opt else None         # manip_loco._resample_commands draws only forward speeds before that
        report = dict(checkpoint=str(path), iteration=d['iter'], terrain=args.eval_terrain, payload_kg=args.eval_payload, push=args.push, pushes=len(pushes), action_delay_steps=args.delay, arm_ik=arm_mode, arm_ik_source=origin, **dict(hardware), training=trained, differs_from_training=differs, seconds=args.seconds, envs=env.num_envs, results=out)
        target = result_path(path, args); keep_other_mode(target, arm_mode); target.write_text(json.dumps(report, indent=1) + '\n')
        print('\nEVAL', path.parent.name, path.name, '->', target.name, '| arm_ik %s (%s)' % (arm_mode, origin))
        if trained:
            changed = ['%s: trained %s, evaluated %s' % (k, trained[k], v) for k, v in (('arm_ik', arm_mode), ('terrain', args.eval_terrain), ('action_delay_steps', args.delay)) if trained[k] != v]
            if not trained['backward_commands']: changed.append('backward_0.4: no backward command in training so far')
            if changed: print('EVAL NOTE: ' + '; '.join(changed))
        for p, a, b in differs: print('EVAL WARNING: %s was %s in training and is %s here' % (p, canonical(a), canonical(b)))
        print('%-20s %6s %7s %7s %7s %7s %6s %6s %6s  %-20s %6s %7s %7s' % ('case', 'fall%', 'vx', 'yaw', 'EE mm', 'p95', 'EE deg', 'h m', 'pitch', 'contact% FL FR RL RR', 'F p99', 'vy', 'vy rms'))
        for name, r in out.items():
            if 'vx' in r: print('%-20s %6.0f %7.3f %7.3f %7.1f %7.1f %6.1f %6.3f %6.1f  %-20s %6.0f %7.3f %7.3f' % (name, r['fall_pct'], r['vx'], r['yaw'], r['ee_mm'], r['ee_p95_mm'], r['ee_deg'], r['height_m'], r['pitch_deg'], r['contact_pct'], r['force_p99_N'], r['vy'], r['vy_rms']))
            else: print('%-20s %6.0f  all fell' % (name, r['fall_pct']))
