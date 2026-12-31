"""Lean, EE error and shoulder margin by goal height and horizontal distance from the arm base."""
import isaacgym, sys, numpy as np, torch
from as2rebot import evaluate as E, run
inner = run.make_env; P = [(.05,.35),(.05,.45),(.05,.55),(.25,.35),(.25,.45),(.25,.55),(.60,.45),(.80,.45)]; log = []
def goals(cz):
    out = []
    for i, (z, d) in enumerate(P):
        r = np.hypot(d, cz - z); out.append(('air' if i < 4 else 'floor', float(r), float(-np.arcsin((cz - z) / r)), 0.))
    return out
E.goals = goals
def make_env(cfg, seed, device):
    env = inner(cfg, seed, device); step = env.step
    def wrapped(a):
        r = step(a); q = env.base_quat; p = torch.asin((2*(q[:,3]*q[:,1]-q[:,2]*q[:,0])).clamp(-1,1))*57.3
        log.append(torch.stack([p, (env.curr_ee_goal_cart_world-env.ee_pos).norm(dim=-1)*1e3, env.dof_pos[:,13], env.reset_buf.float(), env.root_states[:,2]],1).cpu().clone()); return r
    env.step = wrapped; return env
run.make_env = make_env
if __name__ == '__main__':
    sys.argv[0]='run'; run.main(); x = torch.stack(log).numpy(); n = len(P); C = list(E.COMMANDS)
    for c in ('stand','forward_0.4','forward_0.8'):
        b = C.index(c)*n*4
        for i,(z,d) in enumerate(P):
            v = x[260:, b+4*i:b+4*i+4]; print('DIST %-12s h %2.0f d %2.0f  pitch %5.1f  ee %5.1f  J2margin %5.1f  height %.3f  resets %d'%(c,z*100,d*100,v[...,0].mean(),v[...,1].mean(),57.3*(v[...,2].mean()+3.14),v[...,4].mean(),x[:, b+4*i:b+4*i+4,3].sum()))
