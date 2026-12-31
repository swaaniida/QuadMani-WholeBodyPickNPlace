from common import *
kp=[float(v) for v in sys.argv[1].split(',')]; kd=[float(v) for v in sys.argv[2].split(',')]; mode=sys.argv[3]
c=AS2RebotCfg(); J=('hip_joint','thigh_joint','calf_joint')
c.control.stiffness={**dict(zip(J,kp)),'rebot':5.}; c.control.damping={**dict(zip(J,kd)),'rebot':.5}; c.env.episode_length_s=1000; c.env.teleop_mode=True
if mode=='air': c.asset.fix_base_link=True; c.init_state.pos=[0,0,.8]
n=16; e=make(c,n); g0=torch.tensor([[.3828,.4038,0.]]).repeat(n,1)
def st(a):
    e.commands[:]=0; e.curr_ee_goal_sphere[:]=g0; e.ee_goal_orn_delta_rpy.zero_(); e._update_curr_ee_goal(); e.step(a)
z=torch.zeros(n,18)
if mode=='stand':
    e.global_steps=10**7
    for _ in range(150): st(z)
    dq=(e.dof_pos-e.default_dof_pos)[:,:12].abs().mean(0).view(4,3); from legged_gym.envs.manip_loco.manip_loco import euler_from_quat as get_euler_xyz
    rp=get_euler_xyz(e.base_quat); w=lambda a:((a+np.pi)%(2*np.pi)-np.pi)
    h=e.root_states[:,2].mean().item(); pit=57.3*w(rp[1]).mean().item(); F=e.contact_forces[:,e.feet_indices].norm(dim=-1).mean(0).numpy().round(0)
    tq=e.torques[:,:12].abs().mean(0).view(4,3).max(0)[0].numpy().round(1)
    e.root_states[:,7]=0; e.root_states[:,8]=.6
    from isaacgym import gymtorch
    e.gym.set_actor_root_state_tensor(e.sim,gymtorch.unwrap_tensor(e._root_states if hasattr(e,'_root_states') else e.root_states))
    R=[];H=[]
    for _ in range(100): st(z); rr=w(get_euler_xyz(e.base_quat)[0]); R.append(57.3*rr.abs()); H.append(e.base_ang_vel[:,0].abs().clone())
    R=torch.stack(R);H=torch.stack(H); s=[int((H[:,i]>.1).nonzero().max())*.02+.02 if (H[:,i]>.1).any() else 0 for i in range(n)]
    print('OUT stand kp',kp,'kd',kd,'height %.4f (target .3244) pitch %.2f deg'%(h,pit),'joint sag rad max(h,t,c)',dq.max(0)[0].numpy().round(3),'feet N',F,'torque',tq,'| push 0.6m/s roll peak %.1f deg settle %.2fs'%(R.max(0)[0].mean(),np.mean(s)))
else:
    out=[]
    for _ in range(60): st(z)
    for j in range(3):
        a=z.clone(); a[:,j]=.2/e.action_scale.view(-1)[j]; q=[]
        i=e._reindex_all(torch.arange(18.)[None])[0]; dj=int((i[:12]==j).nonzero()[0]); b=e.dof_pos[:,dj].clone()
        # sample at 200 Hz using a hook-free 50 Hz policy step
        for _ in range(40): st(a); q.append((e.dof_pos[:,dj]-b).mean().item())
        s=q[-1]; out.append('%s ss %.3f overshoot %.0f%% t63 %.0fms'%(J[j][:-6],s,100*(max(q)/s-1),20*(1+next(k for k,v in enumerate(q) if v>.63*s))))
        for _ in range(40): st(z)
    # 2 Hz swing-like thigh/calf sinusoid
    for f in (2,4):
        t=np.arange(150)*.02; ref=[];act=[]
        for k in t:
            a=z.clone(); u=.25*np.sin(2*np.pi*f*k); a[:,1]=u/e.action_scale.view(-1)[1]; a[:,2]=-2*u/e.action_scale.view(-1)[2]; st(a); ref.append(u); act.append((e.dof_pos[:,4]-e.default_dof_pos[4]).mean().item())
        r=np.array(ref[50:]);y=np.array(act[50:]); w=np.exp(-2j*np.pi*f*t[50:]); G=(y*w).sum()/(r*w).sum(); out.append('%dHz gain %.2f phase %.0fdeg'%(f,abs(G),np.degrees(np.angle(G))))
    print('OUT air kp',kp,'kd',kd,'; '.join(out))
