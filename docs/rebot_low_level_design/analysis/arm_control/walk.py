"""Walking evaluation with other arm drives and arm controllers; the training code is not changed.
Usage: DRIVE=high CONTROL=GIc python3 walk.py --mode evaluate --device cpu --delay 1 --arm-ik geometry --eval-payload .1 --checkpoint X.pt   (from low-level-as2rebot)
Gravity torque is added as an offset of the joint target, which equals a feedforward torque of an MIT drive. The payload is unknown to the model."""
import isaacgym, os, sys, torch
from as2rebot import evaluate as E, run
kp, kd = {'train': ([400.] * 6, [40.] * 6), 'real': ([120.] * 3 + [18.] * 3, [5.] * 3 + [2.] * 3), 'yam': ([80.] * 3 + [10.] * 3, [5.] * 3 + [1.5] * 3), 'plugin': ([120.] * 3 + [30.] * 3, [5.] * 3 + [2.] * 3), 'openarm': ([240.] * 3 + [25.] * 3, [5.] * 3 + [.3] * 3), 'mid': ([250.] * 3 + [60.] * 3, [5.] * 3 + [2.] * 3), 'high': ([400.] * 3 + [100.] * 3, [5.] * 3 + [2.] * 3)}[os.environ['DRIVE']]
control = os.environ['CONTROL']; use_g = control in ('G', 'GIc'); cap = {'I': None, 'GIc': [3.] * 3 + [1.] * 3}.get(control, 0)
make = E.make_env if hasattr(E, 'make_env') else run.make_env

def make_env(cfg, seed, device):
    env = make(cfg, seed, device); payload = cfg.domain_rand.gripper_added_mass_range[0] if cfg.domain_rand.randomize_gripper_mass else 0.
    for e, a in zip(env.envs, env.actor_handles):
        p = env.gym.get_actor_dof_properties(e, a); p['stiffness'][12:18] = kp; p['damping'][12:18] = kd; assert env.gym.set_actor_dof_properties(e, a, p)
    p = env.gym.get_actor_dof_properties(env.envs[0], env.actor_handles[0]); print('ARM DRIVE', p['stiffness'][12:18], p['damping'][12:18], p['effort'][12:18], control, 'payload', payload)
    t = lambda x: torch.tensor(x, dtype=torch.float, device=env.device); ik = env.arm_ik; ik.lag = t(kd) / t(kp); limit = env.torque_limits[12:18]
    ik.integral_gain = 0. if cap == 0 else .05; ik.integral_limit = (limit if cap in (None, 0) else t(cap)) / t(kp)
    if use_g:
        names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0]); props = env.gym.get_actor_rigid_body_properties(env.envs[0], env.actor_handles[0])
        arm = [i for i, n in enumerate(names) if n.startswith('rebot_link') or n in ('rebot_end_link', 'rebot_finger_left_link', 'rebot_finger_right_link')]
        mass = t([props[i].mass - (payload if i == env.gripper_idx else 0.) for i in arm]); print('ARM BODIES', [names[i] for i in arm], mass.tolist()); solve = env._corrected_ik
        n = env.cfg.env.num_gripper_joints
        def with_gravity(dpos, drot):
            J = env.jacobian_whole[:, arm, 2, -(6 + n):-n]          # vertical velocity of each centre of mass
            return solve(dpos, drot) + 9.81 * (J * mass[None, :, None]).sum(1) / t(kp)
        env._corrected_ik = with_gravity
    return env

E.make_env = make_env; run.make_env = make_env
if __name__ == '__main__': sys.argv[0] = 'run'; run.main()
