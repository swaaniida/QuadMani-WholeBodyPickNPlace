"""Frozen torso IK diagnostics; no physics integration or training."""
from pathlib import Path
import json,numpy as np,mujoco
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
folders={'previous200N':ROOT/'reports/ee_ground_compare_20261114/data_final','current70N':ROOT/'reports/policy_replay_compare_20261118/current_ground64'}
zs={k:np.load(p/'states.npz') for k,p in folders.items()};meta=json.loads((folders['current70N']/'metadata.json').read_text())
m=mujoco.MjModel.from_xml_path(str(folders['current70N']/'render_0.xml'));d=mujoco.MjData(m)
qids=[int(m.joint(n).qposadr[0]) for n in meta['dof_names']];qa=np.array(qids[12:18]);va=np.array([int(m.joint(n).dofadr[0]) for n in meta['dof_names'][12:18]]);limits=np.array([m.jnt_range[int(m.joint(n).id)] for n in meta['dof_names'][12:18]]);lo,hi=limits.T;body=int(m.body('piper_umi_nominal_tcp').id)
results=[]
def pose_error(target,quat):
 actual=d.xquat[body];inv=actual.copy();inv[1:]*=-1;delta=np.empty(4);mujoco.mju_mulQuat(delta,quat,inv);delta[1:]*=np.sign(delta[0])
 return np.r_[target-d.xpos[body],delta[1:]]
for seconds in [15,24,55.5,57]:
 i=int(np.argmin(np.abs(zs['current70N']['time']-seconds)));target=zs['current70N']['target'][i,3].astype(float);goal=zs['current70N']['target_quat'][i,3,[3,0,1,2]].astype(float)
 for body_model in ['previous200N','current70N']:
  z=zs[body_model];root=z['root'][i,3];d.qpos[:3]=root[:3];d.qpos[3:7]=root[[6,3,4,5]];d.qpos[qids]=z['q'][i,3];fixed=d.qpos.copy();initial=fixed[qa].copy();mujoco.mj_forward(m,d)
  initial_error=pose_error(target,goal);actual_error_cm=float(np.linalg.norm(initial_error[:3])*100)
  for kind in ['six_dimensional','position_only']:
   d.qpos[:]=fixed;prev=None
   for iteration in range(1000):
    mujoco.mj_forward(m,d);e=pose_error(target,goal);Jp=np.zeros((3,m.nv));Jr=np.zeros_like(Jp);mujoco.mj_jacBody(m,d,Jp,Jr,body);J=np.r_[Jp[:,va],Jr[:,va]]
    if kind=='position_only':J=J[:3];e=e[:3]
    delta=J.T@np.linalg.solve(J@J.T+.05**2*np.eye(len(e)),e)
    after=np.clip(d.qpos[qa]+np.clip(delta,-.06,.06),lo,hi)
    change=np.linalg.norm(after-d.qpos[qa]);d.qpos[qa]=after
    if change<1e-10:break
   mujoco.mj_forward(m,d);e=pose_error(target,goal)
   results.append({'time_s':float(z['time'][i]),'body_pose':body_model,'test':kind+'_original_DLS_ideal_position_drive','recorded_position_error_cm':actual_error_cm,'final_position_error_cm':float(np.linalg.norm(e[:3])*100),'final_signed_error_cm':(e[:3]*100).tolist(),'final_rotation_error_deg':float(np.degrees(2*np.arcsin(np.clip(np.linalg.norm(e[3:]),0,1)))),'final_joint_rad':d.qpos[qa].tolist(),'near_limit_joints':[meta['dof_names'][12+j] for j,v in enumerate(d.qpos[qa]) if min(v-lo[j],hi[j]-v)<.002],'iterations':iteration+1})
  # Search constrained 6D pose from several initial seeds; local search, not global feasibility proof.
  best=None
  other='previous200N' if body_model=='current70N' else 'current70N'
  seeds=[initial,zs[other]['q'][i,3,12:18],(lo+hi)/2]
  def residual(q):
   d.qpos[:]=fixed;d.qpos[qa]=q;mujoco.mj_forward(m,d);e=pose_error(target,goal);return e
  for seed in seeds:
   fit=least_squares(residual,np.clip(seed,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10)
   e=residual(fit.x);candidate={'norm6':float(np.linalg.norm(e)),'final_position_error_cm':float(np.linalg.norm(e[:3])*100),'final_signed_error_cm':(e[:3]*100).tolist(),'final_rotation_error_deg':float(np.degrees(2*np.arcsin(np.clip(np.linalg.norm(e[3:]),0,1)))),'final_joint_rad':fit.x.tolist(),'near_limit_joints':[meta['dof_names'][12+j] for j,v in enumerate(fit.x) if min(v-lo[j],hi[j]-v)<.002]}
   if best is None or candidate['norm6']<best['norm6']:best=candidate
  results.append({'time_s':float(z['time'][i]),'body_pose':body_model,'test':'three_seed_bounded_six_dimensional_search',**best})
(OUT/'frozen_ik.json').write_text(json.dumps({'results':results,'limitations':'No gravity, contact, PD tracking error or physical integration. Current camera model kinematics; frozen recorded root and legs. DLS duplicated in diagnostic only. Numeric multi-seed search is not a global reachability proof.'},indent=2))
print(json.dumps([r for r in results if r['time_s']>55],indent=2))
