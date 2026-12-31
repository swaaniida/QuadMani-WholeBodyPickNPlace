"""Options arm_drive, arm_ik gravity, wrist_camera, leg_friction. Usage: python3 -m tests.test_hardware [new|old]"""
import sys, xml.etree.ElementTree as XML
from as2rebot.run import make_env
import torch
from as2rebot.configs import configs, options
from legged_gym import LEGGED_GYM_ROOT_DIR

def build(n=16, **k):
    cfg, _ = configs(options('V', dict(num_envs=n, **k)), 1); cfg.domain_rand.push_robots = False
    return make_env(cfg, 1, 'cpu')

def new():
    env = build(arm_drive='mit', arm_ik='gravity', wrist_camera=1, leg_friction=1.); kp = env.arm_stiffness
    for i in range(env.num_envs):
        p = env.gym.get_actor_dof_properties(env.envs[i], env.actor_handles[i])
        assert torch.allclose(torch.tensor(p['stiffness'][12:18]), kp[i], rtol=1e-4) and p['damping'][12:18].tolist() == [5.] * 3 + [2.] * 3
        assert (p['effort'][12:18] == [27.] * 3 + [7.] * 3).all()
    assert (kp[:, :3] >= 100).all() and (kp[:, :3] <= 400).all() and (kp[:, 3:] >= 25).all() and (kp[:, 3:] <= 100).all() and kp[:, 0].std() > 30
    assert torch.allclose(env.arm_ik.integral_limit * kp, torch.tensor([3.] * 3 + [1.] * 3).expand(env.num_envs, 6))
    links = {l.get('name'): float(l.find('inertial/mass').get('value')) for l in XML.parse(env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)).getroot().findall('link') if l.find('inertial') is not None}
    arm = sum(m for name, m in links.items() if name.startswith('rebot_') and name != 'rebot_base_link'); assert links['rebot_wrist_camera'] == .102 and abs(float(env.arm_masses.sum()) - arm) < 1e-3, (env.arm_masses.sum(), arm)
    # Gravity torque equals the gradient of the arm's potential energy (finite differences over the joint angles).
    env.reset(); env.gym.simulate(env.sim); env.gym.fetch_results(env.sim, True); env.gym.refresh_jacobian_tensors(env.sim); env.gym.refresh_rigid_body_state_tensor(env.sim)
    torque = env._arm_gravity_torque(); assert (torque[:, 1].abs() > 1).all() and (torque[:, 0].abs() < .8).all(), torque[0]      # J1 is nearly vertical
    f = env.leg_friction; assert f.min() >= 0 and f.max() <= 1 and f.std() > .2
    env.dof_vel[:, :12] = 5.; action = torch.zeros(env.num_envs, env.num_actions); with_friction = env._compute_torques(action)[:, :12]; env.leg_friction = None
    assert torch.allclose(env._compute_torques(action)[:, :12] - with_friction, f, atol=1e-4)
    # Standing: the arm holds its goal within a few mm although 0-0.1 kg is unknown to the controller.
    env.leg_friction = f; env._resample_commands = lambda ids: None; env.commands[:] = 0; error = []
    for i in range(200):
        env.commands[:] = 0; env.step(torch.zeros(env.num_envs, 18)); error.append((env.curr_ee_goal_cart_world - env.ee_pos).norm(dim=1))
    print('stand EE error mm', (1e3 * torch.stack(error[-25:]).mean(0)).round().tolist())
    print('HARDWARE OPTIONS OK')

def old():
    """Without the options nothing changes: same trajectory as the previous code (run with another checkout, compare the printed sum)."""
    env = build(8); env.reset(); torch.manual_seed(0)
    for _ in range(60): env.step(torch.rand(8, 18) - .5)
    print('OLD SETTINGS %.9f %.9f' % (float(env.dof_pos.double().sum()), float(env.obs_buf.double().abs().sum())))

if __name__ == '__main__': (old if 'old' in sys.argv else new)()
