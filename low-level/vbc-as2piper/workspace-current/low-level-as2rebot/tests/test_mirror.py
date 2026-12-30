"""Mirror check: twice = identity, and a mirrored robot in the simulator stays the mirror image. Usage: python3 -m tests.test_mirror [checkpoint] [arm-ik]"""
import sys
from as2rebot.run import build_model, make_env
from isaacgym import gymtorch
import torch
from as2rebot import mirror
from as2rebot.configs import configs, options

def main():
    x = torch.randn(500, 755); x[:, 62] = torch.rand(500); x[:, 85 + 62::67] = torch.rand(500, 10)
    assert torch.allclose(mirror.observation(mirror.observation(x)), x, atol=1e-6) and torch.equal(mirror.legs(mirror.legs(x[:, :12])), x[:, :12])
    assert not torch.allclose(mirror.observation(x), x)
    n = 32; cfg, train = configs(options('G', dict(num_envs=2 * n, arm_ik=sys.argv[2] if len(sys.argv) > 2 else 'vbc')), 3); cfg.domain_rand.push_robots = False; cfg.noise.add_noise = False; cfg.env.teleop_mode = True
    for f in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + f, False)
    env = make_env(cfg, 3, 'cpu'); model = build_model(train, 'cpu')
    if len(sys.argv) > 1: model.load_state_dict(torch.load(sys.argv[1], map_location='cpu')['model_state_dict'])
    env._resample_commands = lambda ids: None; env.reset(); torch.manual_seed(0)
    env.dof_state.view(env.num_envs, -1, 2)[:, :, 0] = env.default_dof_pos; env.dof_state.view(env.num_envs, -1, 2)[:, :, 1] = 0
    # Robots n.. are the mirror images of robots ..n: position error, command, goal and gait phase.
    offset = torch.zeros(n, 12); offset[:] = .15 * (2 * torch.rand(n, 12) - 1); reorder = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    pos = env.dof_state.view(env.num_envs, -1, 2)[:, :, 0]; pos[:n, :12] += offset; pos[n:, :12] += offset[:, reorder] * torch.tensor([-1., 1., 1.] * 4)
    root = env._root_states.view(env.num_envs, 2, 13)[:, 0]; root[:, 3:7] = torch.tensor([0., 0., 0., 1.]); root[:, 7:] = 0; root[:, 2] = cfg.init_state.pos[2]
    env.gym.set_dof_state_tensor(env.sim, gymtorch.unwrap_tensor(env.dof_state)); env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states))
    command = torch.zeros(n, 3); command[:, 0] = .8 * torch.rand(n); command[:, 2] = 2 * torch.rand(n) - 1; command[:4] = 0
    walk = (command[:, 0].abs() > .2) | (command[:, 2].abs() > .5); command[~walk] = 0
    goal = torch.stack([.4 + .25 * torch.rand(n), .2 + .5 * torch.rand(n), 2 * torch.rand(n) - 1], 1); flip = torch.tensor([1., 1., -1.]); start = env.init_end_ee_sphere.expand(env.num_envs, 3)
    commands, goals = torch.cat([command, command * flip]), torch.cat([goal, goal * flip]); env.gait_indices[:] = 0; env.gait_indices[n:][walk] = .5; obs = None; worst = []
    with torch.no_grad():
        for i in range(60):
            action = torch.zeros(2 * n, 18)
            if obs is not None:
                action[:n, :12] = model.act_inference(obs[:n])[:, :12]; action[n:, :12] = mirror.legs(model.act_inference(mirror.observation(obs[n:]))[:, :12])
            env.commands[:] = commands; env.curr_ee_goal_sphere[:] = start + min(i / 40, 1.) * (goals - start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal()
            obs = env.step(action)[0].clone(); worst.append((mirror.frame(obs[:n, :67]) - obs[n:, :67]).abs())
    e = torch.stack(worst); print('mean mirror error per group at steps 5, 15, 30, 60 (compare: unmirrored difference %.3f)' % float((obs[:n, :67] - obs[n:, :67]).abs().mean()))
    for name, a, b in (('roll/pitch', 0, 2), ('ang vel', 2, 5), ('leg pos', 5, 17), ('arm pos', 17, 23), ('leg vel', 23, 35), ('arm vel', 35, 41), ('last action', 41, 53), ('command', 53, 56), ('goal', 56, 59), ('phase+clock', 62, 67)):
        print('  %-12s' % name, ' '.join('%.4f' % float(e[k, :, a:b].median(0)[0].mean()) for k in (4, 14, 29, 59)))
    assert e[:15, :, 5:17].median(1)[0].mean() < .02 and e[:, :, 53:56].max() < 1e-5 and e[:, :, 62:67].max() < 1e-4
    print('MIRROR OK')

if __name__ == '__main__': main()
