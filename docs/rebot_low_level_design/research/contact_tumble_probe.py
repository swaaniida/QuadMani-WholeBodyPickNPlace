"""Tumbling stress: every body hits the ground. contact_tumble_probe.py TERRAIN(hf|tri|flat|delatin) CHUNK STEPS OUT CHECKPOINT (CPU only)  -> extreme speeds per body, non-finite states"""
import sys, time
sys.path.append('/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-nocontact/.deps')
from isaacgym import gymapi, gymtorch
import torch, numpy as np
from as2rebot.run import make_env, build_model
from as2rebot.configs import configs, options
from legged_gym.envs.manip_loco.manip_loco import ManipLoco
from legged_gym.utils import terrain as TT
terrain, chunk, T, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; n = 256
cfg, train = configs(options('B0', dict(num_envs=n, terrain='flat' if terrain == 'flat' else 'vbc')), 1)
if terrain != 'flat': cfg.terrain.num_rows = cfg.terrain.num_cols = 6; cfg.terrain.border_size = 10; cfg.terrain.trimesh_chunk = chunk; cfg.terrain.mesh_type = 'heightfield' if terrain == 'hf' else 'trimesh'
if terrain == 'delatin':            # the triangulation the PiPER runs used, one mesh
    TT.heightfield_chunk_to_trimesh = None
    import legged_gym.envs.manip_loco.manip_loco as M
    def conv(h, hs, vs): v, t = TT.convert_heightfield_to_trimesh_delatin(h, hs, vs, max_error=.1); return v.astype(np.float32), t.astype(np.uint32)
    M.heightfield_chunk_to_trimesh = conv
cfg.termination.r_threshold = cfg.termination.p_threshold = 100.; cfg.termination.z_threshold = -100.; cfg.init_state.origin_perturb_range = 3.5
env = make_env(cfg, 1, 'cpu'); model = build_model(train, 'cpu'); model.load_state_dict(torch.load(sys.argv[5] if len(sys.argv) > 5 else None, map_location='cpu')['model_state_dict']); model.eval()
names = env.body_names; g = torch.Generator().manual_seed(5); env.reset(); obs = env.get_observations(); V, W, F, Z = [], [], [], []; bad = 0; t0 = time.time()
chk = env.check_termination
def check():
    chk(); s = env.rigid_body_state[:, :len(names)]; V.append(s[..., 7:10].norm(dim=-1).clone()); W.append(s[..., 10:13].norm(dim=-1).clone()); F.append(env.contact_forces.norm(dim=-1)[:, :len(names)].clone()); Z.append((env.root_states[:, 2] - env._termination_ground_height()).clone())
env.check_termination = check
with torch.no_grad():
    for i in range(T):
        if i % 60 == 0:             # throw the robots: random spin and velocity
            env.root_states[:, 7:10] = (torch.rand(n, 3, generator=g) * 2 - 1) * torch.tensor([2., 2., 1.]); env.root_states[:, 10:13] = (torch.rand(n, 3, generator=g) * 2 - 1) * 12.
            env.gym.set_actor_root_state_tensor(env.sim, gymtorch.unwrap_tensor(env._root_states))
        obs = env.step(model.act(obs, hist_encoding=False))[0]; env.meter.clear(); bad += int((~torch.isfinite(obs)).any(1).sum())
        obs = torch.nan_to_num(obs)
S = lambda v: torch.stack(v).numpy()
v, w, f, z = S(V), S(W), S(F), S(Z); np.savez(out, v=v, w=w, f=f, z=z, names=np.array(names))
q = lambda a: ' '.join('%.4g' % x for x in np.nanpercentile(a, [50, 99, 99.9, 99.99, 100]))
P = lambda *a: print('OUT', terrain, chunk, *a, flush=True)
P('sec %.0f' % (time.time() - t0), 'non-finite', bad, 'below ground share %.4f%%' % (100 * (z < 0).mean()), 'lowest %.2f m' % z.min())
P('base spin rad/s p50 99 99.9 99.99 max', q(w[..., 0]), '| base speed', q(v[..., 0])); P('any body force N', q(f.max(-1)))
P('max speed m/s by body', {names[i]: round(float(v[..., i].max()), 1) for i in np.argsort(-v.max((0, 1)))[:6]}, 'max spin', {names[i]: round(float(w[..., i].max())) for i in np.argsort(-w.max((0, 1)))[:6]})
P('force >3000 N', {names[i]: int((f[..., i] > 3000).sum()) for i in np.argsort(-(f > 3000).sum((0, 1)))[:8] if (f[..., i] > 3000).any()})
