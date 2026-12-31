"""Reward terms against body pitch at fixed goals and speeds, policy fixed, sampled actions and sensor noise.
env COND=flat: flat ground, nominal robot, no pushes (as evaluate.py); train: terrain, randomisation and pushes of the training run.
usage: tilt.py POLICY.pt HARDWARE.pt SEED obs|act OUT.npz   env: PER (robots per offset and goal group), T (recorded steps), OFF"""
import sys,os,time
from as2rebot.run import make_env,build_model
from as2rebot.configs import configs,options
import torch,numpy as np
ck,hw,seed,how,out=sys.argv[1:6]; seed=int(seed); PER=int(os.environ.get('PER','50')); T=int(os.environ.get('T','500')); W=int(os.environ.get('W','300'))
OFF=[float(v) for v in os.environ.get('OFF','-6,-4,-2,0,0,2,4,6,9').split(',')]
d=torch.load(ck,map_location='cpu'); h=torch.load(hw,map_location='cpu')['options']; opt={**options(h['preset']),**{k:v for k,v in h.items() if k in options(h['preset'])}}; COND=os.environ.get('COND','flat')
G=[(.25,.35),(.25,.55),(.05,.35),(.05,.55)]; R=[int(v) for v in os.environ.get('REP','24,8,8,8').split(',')]; V=[0.,.4,.8]
cells=[(o,g,v) for o in OFF for g in range(4) for v in range(3) for _ in range(R[g])]; n=len(cells); opt['num_envs']=n
if COND=='flat': opt['terrain']='flat'; opt['leg_friction']=0.
cfg,tr=configs(opt,seed); cfg.env.teleop_mode=True; cfg.env.episode_length_s=10000
if COND=='flat':
    for f in ('friction','base_mass','base_com','motor','gripper_mass'): setattr(cfg.domain_rand,'randomize_'+f,False)
    cfg.domain_rand.push_robots=False
env=make_env(cfg,seed,'cpu'); m=build_model(tr,'cpu'); m.load_state_dict(d['model_state_dict']); m.eval()
off=torch.tensor([c[0] for c in cells]); gi=torch.tensor([c[1] for c in cells]); vi=torch.tensor([c[2] for c in cells]); CZ=float(cfg.goal_ee.sphere_center.z_invariant_offset)
sph=torch.tensor([[np.hypot(d_,CZ-z),-np.arcsin((CZ-z)/np.hypot(d_,CZ-z)),0.] for z,d_ in G],dtype=torch.float); goal=sph[gi]; cmd=torch.zeros(n,3); cmd[:,0]=torch.tensor(V)[vi]
env._resample_commands=lambda ids: env.commands.__setitem__(ids,cmd[ids])
ramp=[0.]; true=env._get_body_orientation
def seen(return_yaw=False):
    r=true(return_yaw)
    if how=='obs' and not return_yaw: r=r.clone(); r[:,1]-=ramp[0]*off/57.2958
    return r
env._get_body_orientation=seen      # rewards use only the roll of this function, pitch_excess reads the quaternion
shift=torch.zeros(18)
if how=='act':                       # leg targets of a body pitched 1 deg more about its centre, feet kept where they are
    import xml.etree.ElementTree as ET, math
    J={j.get('name'):[float(v) for v in j.find('origin').get('xyz').split()] for j in ET.parse(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=os.environ['RROOT'])).getroot().findall('joint')}
    L1=abs(J['FL_calf_joint'][2]); L2=abs(J['FL_foot_joint'][2]) if 'FL_foot_joint' in J else abs(J['FL_foot_fixed'][2]); H=1.
    def leg(hx,deg):
        c,s=math.cos(math.radians(deg)),math.sin(math.radians(deg)); x0=hx-(L1*math.sin(.8)+L2*math.sin(-.8)); z0=-(L1*math.cos(.8)+L2*math.cos(-.8)); x=c*x0-s*z0; z=s*x0+c*z0; dx,dz=x-hx,-z
        k=-math.acos((dx*dx+dz*dz-L1*L1-L2*L2)/(2*L1*L2)); return math.atan2(-dx,dz)-math.atan2(L2*math.sin(k),L1+L2*math.cos(k)),k
    q=torch.zeros(12)
    for i,nm in enumerate(env.dof_names[:12]):
        hx=J[nm[:3]+'hip_joint'][0]
        if 'hip' not in nm: q[i]=(leg(hx,1.)[int('calf' in nm)]-leg(hx,-1.)[int('calf' in nm)])/2
    print('LEG deg/deg',dict(zip(env.dof_names[:12],(q*57.3).round().tolist())),'check',leg(J['FL_hip_joint'][0],0.),L1,L2); sc=torch.as_tensor(env.action_scale).float().flatten(); sc=sc[:12] if len(sc)>1 else sc.expand(12)
    shift[:12]=env._reindex_dog((q/sc)[None])[0]*float(os.environ.get('GAIN','2'))
env.reset(); env.global_steps=d['iter']*24; start=env.init_end_ee_sphere.expand(n,3); obs=env.get_observations(); acc=None; cnt=torch.zeros(n); t0=time.time(); names=None
with torch.no_grad():
    for t in range(W+T):
        q_=min(max((t*env.dt-1)/3,0.),1.); ramp[0]=q_; env.commands[:]=cmd; env.curr_ee_goal_sphere[:]=start+q_*(goal-start); env.ee_goal_orn_delta_rpy.zero_(); env._update_curr_ee_goal(); m.act(obs,hist_encoding=False); a=m.action_mean+m.action_std*torch.randn_like(m.action_mean)
        if how=='act': a=a+ramp[0]*off[:,None]*shift
        env.meter.clear(); env.step(a); obs=env.get_observations()
        if t<W: continue
        rw=env.meter.rewards[-1]; ps=env.meter.posture[-1]; ph=env.meter.physics[-1]; z=env.curr_ee_goal_cart_world[:,2]-env._termination_ground_height()
        # walking mask and goal of this step were possibly redrawn after the reward; use those that the reward saw
        arm=env.dof_pos[:,12:18]; lim=env.dof_pos_limits[12:18]; short=torch.clamp(lim[:,0]+.1-env.arm_request,min=0.)+torch.clamp(env.arm_request-lim[:,1]+.1,min=0.)
        want=10*env.reward_container._low_goal_share(); deg=ps[:,4]*57.2958; fail=ph[:,7]*(1-ph[:,8])
        if names is None:
            names=[k for k in rw if rw[k][1]!=0]; extra=['pitch','pitch2','wanted','err','err2','height','goal_z','fail','ee','j2lim','vx','cmd_vx','cmd_yaw','yawerr2','FL','FR','RL','RR','leg_total','arm_total','yaw_rate']+['q%d'%i for i in range(1,7)]+['short%d'%i for i in range(1,7)]+['pitchrate2']; acc=torch.zeros(n,len(names)+len(extra))
        ex=[deg,deg**2,want,deg-want,(deg-want)**2,ps[:,3],z,fail,ph[:,6],ps[:,1],ph[:,3],env.commands[:,0],env.commands[:,2].abs(),ph[:,2]**2,ph[:,9],ph[:,10],ph[:,11],ph[:,12],ph[:,13],ph[:,14],ph[:,5]]+list(arm.T)+list(short.T)+[env.base_ang_vel[:,1]**2]
        row=torch.stack([(rw[k][0]*rw[k][1]).expand(n) for k in names]+ex,1); acc+=row; cnt+=1
np.savez(out,acc=acc.numpy(),cnt=cnt.numpy(),names=np.array(names+extra),nr=len(names),off=off.numpy(),goal=gi.numpy(),speed=vi.numpy(),mix=min(d['iter']/3000,1.),iter=d['iter']); print('DONE',out,n,'robots %.0f s'%(time.time()-t0),flush=True)
