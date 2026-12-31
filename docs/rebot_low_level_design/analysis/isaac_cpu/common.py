import sys,os,time,copy
import isaacgym
from isaacgym import gymapi,gymutil
import numpy as np, torch
import legged_gym.envs
from legged_gym.utils.helpers import class_to_dict,set_seed
from legged_gym.envs.manip_loco.manip_loco import ManipLoco
from force_ablation.runtime import MeteredEnvironment
from legged_gym.envs.manip_loco.as2_head_orin_config import AS2HeadOrinCfg,AS2HeadOrinCfgPPO
from legged_gym.envs.manip_loco.as2_rebot_config import AS2RebotCfg,AS2RebotCfgPPO
def make(cfg,n=64,plane=True,dr=False,threads=1,seed=1,cls=MeteredEnvironment):
    cfg.env.num_envs=n; cfg.seed=seed
    if plane: cfg.terrain.mesh_type='plane'; cfg.terrain.measure_heights=getattr(cfg.terrain,'measure_heights',False)
    if not dr:
        for f in('randomize_friction','randomize_base_mass','randomize_base_com','randomize_motor','randomize_gripper_mass','push_robots'): setattr(cfg.domain_rand,f,False)
    set_seed(seed); torch.set_num_threads(threads)
    p=gymapi.SimParams(); p.dt=cfg.sim.dt; p.up_axis=gymapi.UP_AXIS_Z; p.gravity=gymapi.Vec3(0,0,-9.81); p.use_gpu_pipeline=False
    d=class_to_dict(cfg.sim); gymutil.parse_sim_config(d,p); p.physx.use_gpu=False; p.physx.num_threads=threads; p.use_gpu_pipeline=False
    return cls(cfg,p,gymapi.SIM_PHYSX,'cpu',True)
