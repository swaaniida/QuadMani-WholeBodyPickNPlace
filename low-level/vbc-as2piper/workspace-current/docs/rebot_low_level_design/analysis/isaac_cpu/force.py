"""Roll out trained PiPER checkpoints (CPU PhysX, 1 thread) and record foot forces; no learning."""
from common import *
from force_ablation.run import build_model
ck,tag,terr=sys.argv[1],sys.argv[2],sys.argv[3]
c=AS2HeadOrinCfg(); c.terrain.num_rows=c.terrain.num_cols=4; c.terrain.border_size=5
if '200N' in ck: # its own sampler/centre only matter through fixed goals below
    pass
n=32; e=make(c,n,plane=terr=='plane')
w=torch.load(ck,map_location='cpu'); m=build_model(AS2HeadOrinCfgPPO(),'cpu'); m.load_state_dict(w['model_state_dict']); m.eval()
T=torch.tensor([[0.,0,0],[.4,0,0],[0,0,.6],[-.4,0,0]]).repeat_interleave(8,0)
e._resample_commands=lambda ids:e.commands.__setitem__(ids,T[ids]); e.reset(); e.global_steps=10**7; e.cfg.env.teleop_mode=True; e.cfg.env.episode_length_s=1000; e.max_episode_length=10**6
F=[];V=[];FZ=[];X=[]
g=e.curr_ee_goal_sphere[0].clone()
with torch.no_grad():
    for i in range(500):
        e.commands.copy_(T); e.curr_ee_goal_sphere[:]=g; e.ee_goal_orn_delta_rpy.zero_(); e._update_curr_ee_goal()
        o=e.get_observations(); a=m.act_inference(o,hist_encoding=True); e.step(a)
        if i>=150: F.append(e.contact_forces[:,e.feet_indices].norm(dim=-1).clone()); V.append(e.base_lin_vel[:,0].clone()); FZ.append((e.rigid_body_state[:,e.feet_indices,2]-e._reward_foot_ground_heights()).clone())
F=torch.stack(F).numpy();V=torch.stack(V).numpy();FZ=torch.stack(FZ).numpy()
np.savez(os.environ['EXPD']+'/%s_%s.npz'%(tag,terr),F=F,V=V,FZ=FZ)
for k,nm in enumerate(('stand','fwd','turn','back')):
    f=F[:,k*8:(k+1)*8]; print('OUT',tag,terr,nm,'vx %.3f'%V[:,k*8:(k+1)*8].mean(),'contact%',(100*(f>2).mean((0,1))).round(0),'mean N',f.mean((0,1)).round(0),'p95',np.percentile(f,95).round(0),'p99',np.percentile(f,99).round(0),'max',f.max().round(0),'clear mm',(1e3*(FZ[:,k*8:(k+1)*8].mean((0,1))-.028)).round(0))
