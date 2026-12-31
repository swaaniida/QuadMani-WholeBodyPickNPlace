"""fixed (robot-count independent) cost of one env step on CPU: few robots, HW2c options. usage: ovh.py N ckpt"""
import sys,time,json
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
import torch,numpy as np
N=int(sys.argv[1]); d=torch.load(sys.argv[2],map_location='cpu')
opt={**options('B0'),**{k:v for k,v in d['options'].items() if v is not None}}; opt.update(num_envs=N)
cfg,tr=configs(opt,1); cfg.terrain.num_rows=cfg.terrain.num_cols=4; cfg.terrain.border_size=5
torch.set_num_threads(1)
env=make_env(cfg,1,'cpu'); m=build_model(tr,'cpu'); T={}; C={}
def wrap(o,n,lab=None):
    f=getattr(o,n)
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k); T[lab or n]=T.get(lab or n,0)+time.perf_counter()-t; C[lab or n]=C.get(lab or n,0)+1; return r
    setattr(o,n,g)
for n in ('_compute_torques','post_physics_step','compute_reward','compute_observations','check_termination','_post_physics_step_callback','reset_idx','control_ik','_update_curr_ee_goal'):
    if hasattr(env,n): wrap(env,n)
class G:                                      # time every gym call
    def __init__(s,g): s.__dict__['g']=g
    def __getattr__(s,n):
        f=getattr(s.g,n)
        def h(*a,**k):
            t=time.perf_counter(); r=f(*a,**k); lab='gym.simulate+fetch' if n in('simulate','fetch_results') else 'gym.other'; T[lab]=T.get(lab,0)+time.perf_counter()-t; C[lab]=C.get(lab,0)+1; return r
        return h
env.gym=G(env.gym); obs=env.get_observations()
from torch.utils._python_dispatch import TorchDispatchMode
with torch.no_grad():
    for i in range(20): env.step(m.act_inference(env.get_observations(),hist_encoding=False))
    T.clear(); C.clear(); K=120; t0=time.perf_counter(); ta=0
    for i in range(K):
        t=time.perf_counter(); a=m.act_inference(env.get_observations(),hist_encoding=False); ta+=time.perf_counter()-t; env.step(a)
    tot=time.perf_counter()-t0
    print('N',N,'ms per env step %.2f'%(1e3*tot/K),'policy %.2f'%(1e3*ta/K)); 
    for k,v in sorted(T.items(),key=lambda x:-x[1]): print('  %-32s %.2f ms  %.0f calls'%(k,1e3*v/K,C[k]/K))
    from torch.profiler import profile,ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU]) as p:
        for i in range(5): env.step(a)
    ka=p.key_averages(); print('torch ops per step %d'%(sum(k.count for k in ka)/5),[(k.key,k.count//5) for k in sorted(ka,key=lambda k:-k.count)[:14]], 'sync-like',{k.key:k.count//5 for k in ka if k.key in('aten::nonzero','aten::item','aten::_local_scalar_dense','aten::is_nonzero')})
