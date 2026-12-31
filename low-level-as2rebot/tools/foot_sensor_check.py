"""Compare the two sources of foot force: PhysX net contact force and the foot force sensors.
Isaac Gym documents net contact force as unreliable on triangle meshes. Average vertical force must equal body weight.
"""
import argparse
from isaacgym import gymapi        # must come before torch
import torch, numpy as np
from as2rebot.run import HW, build_model, make_env
from as2rebot.configs import configs, options

p = argparse.ArgumentParser(description=__doc__); p.add_argument('--mesh', choices=['flat', 'trimesh', 'heightfield'], default='trimesh')
p.add_argument('--num-envs', type=int, default=64); p.add_argument('--device', default='cuda:0'); p.add_argument('--checkpoint', default='checkpoints/piper70N_45000.pt')
p.add_argument('--full-map', action='store_true', help='the training map instead of 6 x 6 tiles'); a = p.parse_args()

cfg, train = configs(options('B0', dict(num_envs=a.num_envs, terrain={'flat': 'flat', 'trimesh': 'mixed_trimesh', 'heightfield': 'mixed'}[a.mesh])), 1)
for f in ('friction', 'base_mass', 'base_com', 'motor', 'gripper_mass'): setattr(cfg.domain_rand, 'randomize_' + f, False)
cfg.domain_rand.push_robots = False; cfg.env.teleop_mode = True
if a.mesh != 'flat' and not a.full_map: cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10
env = make_env(cfg, 1, a.device); model = build_model(train, env.device)
model.load_state_dict(torch.load(a.checkpoint, map_location=env.device)['model_state_dict']); model.eval()
env._resample_commands = lambda ids: None; weight = HW['mass_kg'] * 9.81
for name, vx in (('stand', 0.), ('walk', .4)):
    env.commands[:] = 0; env.reset(); net, sen, flag = [], [], []; falls = 0
    with torch.no_grad():
        for i in range(300):
            env.commands[:] = 0; env.commands[:, 0] = vx
            env.step(model.act_inference(env.get_observations(), hist_encoding=True))
            falls += int((env.reset_buf.bool() & ~env.time_out_buf).sum())
            if i >= 100: net.append(env.contact_forces[:, env.feet_indices].clone()); sen.append(env.force_sensor_tensor[..., :3].clone()); flag.append(env.contact_filt.clone())
    net, sen = torch.stack(net), torch.stack(sen); n, s = net.norm(dim=-1), sen.norm(dim=-1)
    r = net[..., 2].sum(-1).mean(0) / weight; air = n < .1
    print('RESULT %-11s %-5s net contact: vertical/weight %.2f, robots below half %d of %d, falls %d, feet in contact %.0f%%, contact flag used in training %.0f%%' % (a.mesh, name, r.mean(), (r < .5).sum(), len(r), falls, 100 * (n > 2).float().mean(), 100 * torch.stack(flag).float().mean()))
    print('RESULT %-11s %-5s foot sensor: ' % (a.mesh, name) + ', '.join('>%.1f N %.0f%% (same as net contact %.1f%%)' % (t, 100 * (s > t).float().mean(), 100 * ((s > t) == (n > 2)).float().mean()) for t in (.7, 1., 1.5)))
