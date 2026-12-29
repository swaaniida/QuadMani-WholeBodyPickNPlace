from common import *
import wandb; wandb.log=lambda *a,**k:None; wandb.save=lambda *a,**k:None
mode=sys.argv[1]; c=AS2RebotCfg()
if mode=='stand':
    n=16; e=make(c,n); e.cfg.env.teleop_mode=True; e.max_episode_length=10**6; e._resample_commands=lambda ids:None; e.reset(); g=torch.tensor(c.goal_ee.ranges.init_pos_start); F=[];E0=None
    for i in range(300):
        e.commands[:]=0; e.curr_ee_goal_sphere[:]=g; e.ee_goal_orn_delta_rpy.zero_(); e._update_curr_ee_goal(); e.step(torch.zeros(n,18)); er=(e.curr_ee_goal_cart_world-e.ee_pos).norm(dim=-1).mean().item()
        if i==0: E0=er
        if i>150: F.append(e.contact_forces.norm(dim=-1).clone())
    F=torch.stack(F).mean((0,1)); print('OUT stand resets',int(e.reset_buf.sum()),'ee err mm start %.1f end %.1f'%(1e3*E0,1e3*er),'h %.3f'%e.root_states[:,2].mean(),'feet N',F[e.feet_indices].numpy().round(0),'other contact',[e.body_names[i] for i in range(len(F)) if F[i]>.5 and i not in e.feet_indices.tolist()],'obs',tuple(e.obs_buf.shape),'dof',e.num_dofs,'mass %.2f'%sum(p.mass for p in e.gym.get_actor_rigid_body_properties(e.envs[0],0)))
else:
    from force_ablation.run import build_model
    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    c.terrain.num_rows=c.terrain.num_cols=3; c.terrain.border_size=5
    e=make(c,32,plane=mode=='ppo_plane',dr=True); t=AS2RebotCfgPPO(); t.runner.max_iterations=22
    r=OnPolicyRunner(e,class_to_dict(t),log_dir=os.environ['EXPD']+'/ppo_'+mode,device='cpu'); w0=[p.clone() for p in r.alg.actor_critic.parameters()]
    T=time.time(); bad=0
    r.learn(num_learning_iterations=22,init_at_random_ep_len=True)
    ok=all(torch.isfinite(p).all() for p in r.alg.actor_critic.parameters()); ch=sum(float((a-b).abs().sum())>0 for a,b in zip(w0,r.alg.actor_critic.parameters()))
    print('OUT',mode,'22 iters ok, finite',ok,'params changed %d/%d'%(ch,len(w0)),'obs finite',bool(torch.isfinite(e.obs_buf).all()),'%.0fs'%(time.time()-T))
