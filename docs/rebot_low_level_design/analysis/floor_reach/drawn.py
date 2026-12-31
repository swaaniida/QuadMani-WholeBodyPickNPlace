import isaacgym,sys,numpy as np,torch
sys.path.insert(0,'../../frm'); from kin import ik
from isaacgym.torch_utils import quat_mul,quat_conjugate,quat_rotate_inverse
from as2rebot.configs import configs,options; from as2rebot.run import make_env
torch.set_num_threads(1); h=torch.load('../../frm/ck/HW2c_8000.pt',map_location='cpu')['options']; opt={**options('V'),**{k:v for k,v in h.items() if k in options('V')},'num_envs':500,'terrain':'flat'}
cfg,_=configs(opt,1); env=make_env(cfg,1,'cpu'); torch.manual_seed(1); env.reset(); ids=torch.arange(500); G=[];O=[];Q=[]
for _ in range(40):
    env._resample_ee_goal(ids); env.curr_ee_goal_sphere[:]=env.ee_goal_sphere; yq=env.base_yaw_quat; env.goal_timer[:]=10**6; env._update_curr_ee_goal(); g=env.curr_ee_goal_cart_world-env.root_states[:,:3]; g=quat_rotate_inverse(yq,g); g[:,2]=env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height(); G.append(g.clone()); O.append(quat_mul(quat_conjugate(yq),env.ee_goal_orn_quat).clone()); Q.append(env.ee_goal_sphere.clone())
G,O,Q=[torch.cat(v).numpy() for v in (G,O,Q)]; z=G[:,2]; d=Q[:,0]*np.cos(Q[:,1]); n=len(z); f=np.where(z<.2)[0]; print('drawn',n,'z<.2 %.1f%%'%(100*(z<.2).mean()),'z<.1 %.1f%%'%(100*(z<.1).mean()),'z<.1,d>=.5 %.2f%%'%(100*((z<.1)&(d>=.5)).mean()),'z<.1,d>=.55 %.2f%%'%(100*((z<.1)&(d>=.55)).mean()),'z<.2,d>=.5 %.2f%%'%(100*((z<.2)&(d>=.5)).mean()))
def lean(k): return np.interp(d[k],[.35,.45,.55],k_l)
for nm,k_l,H in (('6400 stand',(8.34,8.73,9.77),.295),('6400 walk',(7.52,8.05,9.11),.298),('8000 stand',(7.66,7.90,8.67),.307),('8000 walk',(7.53,7.79,8.58),.296),('10/12/14 at .324',(10,12,14),.3244),('10/12/14 at .304',(10,12,14),.304)):
    m=[]
    for k in f:
        y=Q[k,2]; r=ik(G[k],O[k],float(np.interp(d[k],[.35,.45,.55],k_l)),H,0.,q0=(y,-2.9,-1.6,-.2,0.,0.)); m.append(r[0] if r[2]<1e-4 else np.nan)
    m=np.array(m); print('%-18s of all drawn: margin<0 %.2f%%, <5.7 %.2f%%, unsolved %.2f%% | of floor goals <0 %.1f%% <5.7 %.1f%%'%(nm,100*(m<0).sum()/n,100*(m<5.73).sum()/n,100*np.isnan(m).sum()/n,100*np.nanmean(m<0),100*np.nanmean(m<5.73)))
