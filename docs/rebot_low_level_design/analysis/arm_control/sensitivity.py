"""One uncertain hardware value at a time on a trained policy. Usage: CASE=armature2 DRIVE=high CONTROL=GIc python3 sensitivity.py <walk.py arguments>"""
import walk, os, sys, torch
from as2rebot import evaluate as E, run
case = os.environ['CASE']; inner = E.make_env

def make_env(cfg, seed, device):
    if case == 'delay2': cfg.env.action_delay = 2
    if case == 'slippery': cfg.terrain.static_friction = cfg.terrain.dynamic_friction = .3
    env = inner(cfg, seed, device); g = env.gym; rand = lambda x, s: x + s * (2 * torch.rand_like(x) - 1)
    for e, a in zip(env.envs, env.actor_handles):
        if case.startswith('armature') or case == 'arm_armature':
            p = g.get_actor_dof_properties(e, a)
            if case == 'arm_armature': p['armature'][12:18] = [.03] * 3 + [.01] * 3
            else: p['armature'][:12] *= float(case[8:])
            assert g.set_actor_dof_properties(e, a, p)
        if case.startswith('base'):
            p = g.get_actor_rigid_body_properties(e, a); p[env.base_body_index].mass += float(case[4:]); assert g.set_actor_rigid_body_properties(e, a, p, recomputeInertia=False)
    if case.startswith('torque'): env.torque_limits[:12] *= float(case[6:])
    if case.startswith('strength'): env.motor_strength[:, :12] *= float(case[8:])
    if case in ('half', 'friction1', 'friction2'):
        torques = env._compute_torques; state = dict(n=0, last=None)
        def compute(actions):
            n = state['n'] % env.cfg.control.decimation; state['n'] += 1
            use = actions if case != 'half' or n >= 2 or state['last'] is None else state['last']      # the new action arrives 10 ms later still
            if n == env.cfg.control.decimation - 1: state['last'] = actions.clone()
            out = torques(use)
            if case != 'half': out[:, :12] -= float(case[8:]) * torch.tanh(env.dof_vel[:, :12] / .1)
            return out
        env._compute_torques = compute
    if case in ('noise', 'imu'):
        observe, tilt = env.compute_observations, env._get_body_orientation; bias = .035 * (2 * torch.rand(env.num_envs, 2, device=env.device) - 1).sign()
        env._get_body_orientation = lambda *a: tilt(*a) + (rand(torch.zeros_like(bias), .03) if case == 'noise' else bias)
        def noisy():
            keep = env.base_ang_vel, env.dof_pos, env.dof_vel
            if case == 'noise': env.base_ang_vel, env.dof_pos, env.dof_vel = rand(keep[0], .2), rand(keep[1], .01), rand(keep[2], 1.5)
            observe(); env.base_ang_vel, env.dof_pos, env.dof_vel = keep
        env.compute_observations = noisy
    print('CASE', case); return env

E.make_env = run.make_env = make_env
if __name__ == '__main__': sys.argv[0] = 'run'; run.main()
