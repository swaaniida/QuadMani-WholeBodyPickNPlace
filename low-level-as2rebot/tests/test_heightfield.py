"""The heightfield must lie exactly where the height map used by rewards and termination says it is (non-square map)."""
import sys
from isaacgym import gymapi  # before torch
import torch
from as2rebot.configs import configs, options
from as2rebot.run import make_env
device = sys.argv[1] if len(sys.argv) > 1 else 'cuda:0'
for kind in ('mixed_trimesh', 'mixed'):
    cfg, _ = configs(options('B0', dict(num_envs=120, terrain=kind)), 1); cfg.domain_rand.push_robots = False
    cfg.terrain.num_rows, cfg.terrain.num_cols, cfg.terrain.border_size, cfg.terrain.flat_fraction = 3, 6, 5, 0.
    env = make_env(cfg, 1, device); env._resample_commands = lambda ids: None; gaps = []
    for i in range(100):
        env.commands[:] = 0; env.step(torch.zeros(120, 18, device=env.device))
        if i > 60:
            z = env.rigid_body_state[:, env.feet_indices, 2] - env._reward_foot_ground_heights(); on = env.contact_forces[:, env.feet_indices].norm(dim=-1) > 20
            gaps.append(z[on])
    g = torch.cat(gaps) * 1000; print('GAP %-13s foot centre above map: median %.1f mm, 1%% %.1f, 99%% %.1f, spread %.1f mm' % (kind, g.median(), g.kthvalue(max(1, len(g) // 100))[0], g.kthvalue(int(len(g) * .99))[0], g.std()))
    if kind == 'mixed_trimesh': ref = g.median(), g.std()
    assert abs(g.median() - ref[0]) < 3 and g.std() < 1.3 * ref[1], 'Terrain and height map do not match'   # a wrong layout doubles the spread
    env.gym.destroy_sim(env.sim)
print('HEIGHTFIELD OK')
