"""Per-term reward of (a) trained policy standing with a lifted foot vs (b) plain four-foot stand, same robot/goal."""
from common import *
from force_ablation.run import build_model
ck,nm=sys.argv[1],sys.argv[2]; c=AS2HeadOrinCfg(); n=8; e=make(c,n)
m=None
if ck!='zero': m=build_model(AS2HeadOrinCfgPPO(),'cpu'); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval()
e._resample_commands=lambda ids:None; e.commands[:]=0; e.reset(); e.commands[:]=0; e.global_steps=10**7; e.cfg.env.teleop_mode=True; e.max_episode_length=10**6
g=e.curr_ee_goal_sphere[0].clone(); F=[]
with torch.no_grad():
    for i in range(350):
        e.commands[:]=0; e.curr_ee_goal_sphere[:]=g; e.ee_goal_orn_delta_rpy.zero_(); e._update_curr_ee_goal()
        e.step(m.act_inference(e.get_observations(),hist_encoding=True) if m else torch.zeros(n,18))
        if i==200: e.meter.clear()
        if i>200: F.append(e.contact_forces[:,e.feet_indices].norm(dim=-1).clone())
s=e.meter.summary(); F=torch.stack(F)
r={k[len('RewardWeighted/'):]:round(v,4) for k,v in s.items() if k.startswith('RewardWeighted') and abs(v)>1e-3}
print('OUT',nm,'leg total %.4f'%s['RewardTotal/leg_before_div100'],'arm %.4f'%s['RewardTotal/arm_before_div100'],'h %.3f'%e.root_states[:,2].mean(),'F',F.mean((0,1)).numpy().round(0)); print('OUT  ',r)
