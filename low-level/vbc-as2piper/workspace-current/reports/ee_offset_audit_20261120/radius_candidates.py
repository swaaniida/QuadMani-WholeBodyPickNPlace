"""Offline bounded arm IK and modeled static gravity. No config changes/rollout."""
from pathlib import Path
import json,numpy as np,mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parents[2];out=Path(__file__).with_suffix('.json')
m=mujoco.MjModel.from_xml_path(str(root/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));d=mujoco.MjData(m)
qa=np.array([int(m.joint('piper_joint'+str(i)).qposadr[0]) for i in range(1,7)]);va=np.array([int(m.joint('piper_joint'+str(i)).dofadr[0]) for i in range(1,7)]);lim=np.array([m.jnt_range[m.joint('piper_joint'+str(i)).id] for i in range(1,7)]);lo,hi=lim.T
body=m.body('piper_umi_nominal_tcp').id;center=np.array([.22435,0,.4563069024246581]);alpha=2.455216137744035
seeds=[np.array([0,1.1,-.55,0,0,0]),(lo+hi)/2,np.array([0,2.9,-1.4,.1,.1,0])];rows=[]
for r in [.50,.55,.60,.65,.70,.80]:
 for elevation in ['ground',0,30,60]:
  phi=np.arcsin((.02-center[2])/r) if elevation=='ground' else np.radians(elevation)
  for yaw in [0,1.2]:
   target=center+r*np.array([np.cos(phi)*np.cos(yaw),np.cos(phi)*np.sin(yaw),np.sin(phi)])
   goal=Rotation.from_euler('xyz',[0,alpha-phi,yaw])
   for posture,pitch,lower in [('standing',0,0),('crouch20',20,.06)]:
    d.qpos[:]=m.qpos0;d.qpos[:3]=[0,0,.3244069024246581-lower];q=Rotation.from_euler('y',pitch,degrees=True).as_quat();d.qpos[3:7]=q[[3,0,1,2]]
    def residual(q):
     d.qpos[qa]=q;mujoco.mj_forward(m,d)
     actual=Rotation.from_matrix(d.xmat[body].reshape(3,3))
     return np.r_[d.xpos[body]-target,(goal.inv()*actual).as_rotvec()]
    best=None
    for seed in seeds:
     fit=least_squares(residual,np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=120,ftol=1e-8,xtol=1e-8,gtol=1e-8)
     e=residual(fit.x)
     if best is None or np.linalg.norm(e)<best[0]:best=(np.linalg.norm(e),fit.x.copy(),e.copy())
     if np.linalg.norm(e[:3])<1e-4 and np.linalg.norm(e[3:])<1e-3:break
    _,q,e=best;residual(q);jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacBody(m,d,jp,jr,body);J=np.r_[jp[:,va],jr[:,va]]
    rows.append(dict(radius_m=r,elevation=elevation,yaw_rad=yaw,posture=posture,position_error_mm=float(np.linalg.norm(e[:3])*1000),rotation_error_deg=float(np.degrees(np.linalg.norm(e[3:]))),ik_success=bool(np.linalg.norm(e[:3])<.002 and np.linalg.norm(e[3:])<np.radians(1)),max_abs_arm_gravity_Nm=float(np.max(np.abs(d.qfrc_bias[va]))),arm_gravity_Nm=d.qfrc_bias[va].tolist(),minimum_joint_limit_margin_deg=float(np.degrees(np.min(np.minimum(q-lo,hi-q)))),jacobian_smin_mixed_units=float(np.linalg.svd(J,compute_uv=False)[-1]),q_rad=q.tolist()))
 out.write_text(json.dumps({'limitations':'Finite multiseed local IK. No collision, leg IK, CoM, torque limit certification or physical rollout. Crouch torso is prescribed, not stability verified. Gravity is URDF model only. Zero orientation perturbations. IK success tolerance 2mm/1degree. Jacobian mixes m and rad.','results':rows},indent=2))
 print('radius',r,[(p,sum(x['ik_success'] for x in rows if x['radius_m']==r and x['posture']==p)) for p in ['standing','crouch20']],flush=True)
