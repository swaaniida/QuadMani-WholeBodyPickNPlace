"""Why is the EE off floor goals? joint limit / torque / singularity / sag; optional integral on the IK target."""
import sys
from as2rebot.run import make_env,build_model
import torch,numpy as np
from as2rebot.configs import configs,options
ck,walk,ki,name=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; N=320
cfg,tr=configs(options('C',dict(num_envs=N)),7); cfg.domain_rand.push_robots=False
env=make_env(cfg,7,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(torch.load(ck,map_location='cpu')['model_state_dict']); m.eval()
env.global_steps=10**9; env._resample_commands=lambda ids: None; torch.manual_seed(7); np.random.seed(7); env.reset()
ik=env._control_ik; I=torch.zeros(N,6); last={}
def patched(d):
    global I
    u=ik(d); last['u']=u.clone(); last['raw']=u+env.dof_pos[:,12:18]
    if ki>0:
        I=torch.clamp(I+ki*u,-.3,.3); I[env.episode_length_buf<2]=0; return u+I
    return u
env._control_ik=patched; L=[]; B=[]; fall=0; lo,hi=env.dof_pos_limits[12:18,0],env.dof_pos_limits[12:18,1]
with torch.no_grad():
    for i in range(360):
        env.commands[:]=0; env.commands[:,0]=walk; env.step(m.act_inference(env.get_observations(),hist_encoding=True))
        if i>60:
            fall+=int((env.reset_buf.bool()&~env.time_out_buf.bool()).sum()); g=env._termination_ground_height(); q=env.dof_pos[:,12:18]
            e=env.curr_ee_goal_cart_world-env.ee_pos; B.append(torch.stack([q[:,1],((env.root_states[:,2]-g)),env.dof_pos_limits[13,1]-last['raw'][:,1]],1).clone()); sv=torch.linalg.svdvals(env.ee_j_eef)[:,-1]
            lim=((q<lo+.03)|(q>hi-.03)); r=env.curr_ee_goal_sphere[:,0]
            L.append(torch.cat([e.norm(dim=1,keepdim=True)*1e3,-e[:,2:]*1e3,(env.curr_ee_goal_cart_world[:,2]-g)[:,None],lim.float(),sv[:,None],r[:,None],(env.curr_ee_goal_cart_world[:,:2]-env.ee_pos[:,:2]).norm(dim=1,keepdim=True)*1e3],1).clone())
x=torch.stack(L).numpy().reshape(-1,12); f=x[:,2]<.2
def p(k): return '%.1f mm (p95 %.0f, z %+.0f, xy %.0f, n %.0f%%)'%(x[k,0].mean(),np.quantile(x[k,0],.95),-x[k,1].mean(),x[k,11].mean(),100*k[f].mean() if k.any() else 0) if k.sum()>50 else '-'
L_=x[:,3:9].any(1); s=x[:,9]<.05
print('ARM %-5s walk %.1f ki %.2f falls %d | floor all %s | air %.1f'%(name,walk,ki,fall,p(f),x[~f,0].mean()))
print('   at joint limit:',p(f&L_),'| not at limit, singular<.05:',p(f&~L_&s),'| neither:',p(f&~L_&~s))
print('   joint-limit share J1-6 %',(100*x[f,3:9].mean(0)).round(0).tolist(),'| by radius <.45',p(f&(x[:,10]<.45)),' .45-.55',p(f&(x[:,10]>=.45)&(x[:,10]<.55)),' >.55',p(f&(x[:,10]>=.55)),flush=True)

b=torch.stack(B).numpy().reshape(-1,3); at=f&(x[:,4]>0); print('J2',name,'q at limit mean %.2f (upper 0, lower -3.14); body height at limit %.3f, elsewhere %.3f; wanted beyond upper limit %.0f%% of floor samples'%(b[at,0].mean(),b[at,1].mean(),b[f&~at,1].mean(),100*(b[f,2]<0).mean()))
