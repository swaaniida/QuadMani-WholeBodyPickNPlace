import sys; sys.argv,A=[sys.argv[0]],sys.argv[1:]
from as2rebot.run import *
from as2rebot.configs import configs,options
import torch,numpy as np
ck,name=A[0],A[1]; N=int(A[2]); T=int(A[3])
opt=options('V',dict(terrain='rough',leg_box='yaw',num_envs=N)); 
if len(A)>4: opt['arm_limit']=float(A[4])
ec,tc=configs(opt,1); env=make_env(ec,1,'cpu'); d=torch.load(ck,map_location='cpu'); pol=build_model(tc,'cpu'); pol.load_state_dict(d['model_state_dict'],strict=True)
env.global_steps=d['global_steps']
names=env.gym.get_actor_rigid_body_names(env.envs[0],env.actor_handles[0]) if hasattr(env,'actor_handles') else env.body_names
pi=env.penalized_contact_indices.tolist(); armi=[i for i,n in enumerate(names) if i<env.contact_forces.shape[1] and any(s in n.lower() for s in ('link1','link2','link3','link4','link5','link6','grip','finger','hand','jaw')) and i not in pi]
torch.manual_seed(0); obs=env.get_observations(); obs=obs[0] if isinstance(obs,tuple) else obs
env.episode_length_buf=torch.randint_like(env.episode_length_buf,high=int(env.max_episode_length))
R=[]
with torch.no_grad():
    for t in range(T):
        out=env.step(pol.act(obs,False)); obs=out[0]
        if t<75: continue
        f=env.contact_forces.norm(dim=-1); rp=env._get_body_orientation(); gh=env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height()
        R.append(torch.cat([f[:,pi],f[:,armi].max(1,keepdim=True)[0] if armi else f[:,:1]*0,rp[:,:2],env.commands[:,[0,2]],gh[:,None]],1))
X=torch.stack(R).flatten(0,1); n=len(pi); F,arm,roll,pitch,vx,wz,gh=X[:,:n],X[:,n],X[:,n+1],X[:,n+2]*57.3,X[:,n+3],X[:,n+4],X[:,n+5]
c=F>.1
print('##',name,'rows',len(X),'penalized',[names[i] for i in pi],'arm bodies',[names[i] for i in armi],flush=True)
print(name,"weighted collision per step %.3f"%(-10*c.float().sum(1).mean()*1.),"dt",env.dt)
for j,i in enumerate(pi):
    if c[:,j].float().mean()>2e-4: print('%s %-16s share %.4f  median N %.1f p90 %.0f | arm also in contact %.2f'%(name,names[i],c[:,j].float().mean(),F[c[:,j],j].median(),F[c[:,j],j].quantile(.9),(arm[c[:,j]]>.1).float().mean()))
tot=c.float().sum(1)
def g(l,m): 
    if m.sum()>200: print('%s  %-22s n%7d collision %.4f pitch %.1f roll %.1f'%(name,l,m.sum(),tot[m].mean(),pitch[m].mean(),roll[m].abs().mean()*57.3))
st=(vx.abs()<.1)&(wz.abs()<.1); g('all',tot>-1); g('stand',st); g('walk vx>.5',vx>.5); g('walk .1-.5',(vx>.1)&(vx<=.5)); g('turn |wz|>.5',wz.abs()>.5); g('floor goal<.3',gh<.3); g('air goal>=.3',gh>=.3)
for a,b in ((-90,-20),(-20,-10),(-10,-5),(-5,0),(0,5),(5,90)): g('pitch %d..%d'%(a,b),(pitch>a)&(pitch<=b))
