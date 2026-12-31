"""Joint torques, foot load and joint angles at a given goal. Usage: OUT=file python3 load.py <evaluate arguments>"""
import isaacgym, os, sys, json, numpy as np, torch
from as2rebot import evaluate as E, run
inner = run.make_env
def make_env(cfg, seed, device):
    env = inner(cfg, seed, device); step = env.step; log = []; env._load = log
    def wrapped(a):
        r = step(a); t = env.torques.detach()
        fz = env.contact_forces[:, env.feet_indices, 2]
        log.append(torch.cat([t[:, :18].abs(), fz, env.dof_pos[:, 12:18], env.root_states[:, 2:3]], 1).cpu().clone()); return r
    env.step = wrapped; global ENV; ENV = env; return env
run.make_env = make_env
if __name__ == '__main__':
    sys.argv[0] = 'run'; run.main()
    x = torch.stack(ENV._load).numpy()[260:]; names = np.repeat([c for c in E.COMMANDS for _ in range(8)], 4); floor = np.tile(np.repeat([0]*4+[1]*4, 4), len(E.COMMANDS)).astype(bool)
    out = {}
    for c in ('stand', 'forward_0.4', 'turn_0.6'):
        for k in (0, 1):
            v = x[:, (names == c) & (floor == bool(k))].mean((0, 1)); fz = v[18:22]
            out[c+('/floor' if k else '/air')] = dict(hip=v[[0,3,6,9]].mean().item(), thigh_front=v[[1,4]].mean().item(), thigh_rear=v[[7,10]].mean().item(), calf_front=v[[2,5]].mean().item(), calf_rear=v[[8,11]].mean().item(), J1=v[12].item(), J2=v[13].item(), J3=v[14].item(), J4=v[15].item(), front_share=(fz[:2].sum()/fz.sum()).item(), q2=v[23].item(), q3=v[24].item())
    json.dump(out, open(os.environ['OUT'], 'w'))
    print('dof order', ENV.dof_names[:18]); print('LOAD', os.environ['OUT'])
