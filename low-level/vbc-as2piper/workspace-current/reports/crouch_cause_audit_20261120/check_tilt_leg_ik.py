"""Offline kinematics only: retain old torso/arm pose and lower RR to the plane."""
from pathlib import Path
import json,numpy as np,mujoco
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
folder=ROOT/'reports/ee_ground_compare_20261114/data_final';z=np.load(folder/'states.npz');meta=json.loads((folder/'metadata.json').read_text())
m=mujoco.MjModel.from_xml_path(str(ROOT/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));d=mujoco.MjData(m)
qids=[int(m.joint(name).qposadr[0]) for name in meta['dof_names']]
leg=['RR_hip_joint','RR_thigh_joint','RR_calf_joint'];qa=np.array([int(m.joint(n).qposadr[0]) for n in leg]);va=np.array([int(m.joint(n).dofadr[0]) for n in leg]);ranges=np.array([m.jnt_range[int(m.joint(n).id)] for n in leg]);feet=['FL_foot','FR_foot','RL_foot','RR_foot'];rows=[]
for t in [12,15,18,21,24,27]:
 i=int(np.argmin(np.abs(z['time']-t)));root=z['root'][i,3];d.qpos[:3]=root[:3];d.qpos[3:7]=root[[6,3,4,5]];d.qpos[qids]=z['q'][i,3];mujoco.mj_forward(m,d)
 foot=d.body('RR_foot').xpos.copy();target=foot.copy();target[2]=.028;before=d.qpos[qa].copy();ee_before=d.body('piper_umi_nominal_tcp').xpos.copy();xyzquat=d.qpos[:7].copy()
 for n in range(60):
  mujoco.mj_forward(m,d);err=target-d.body('RR_foot').xpos
  if np.linalg.norm(err)<1e-6:break
  J=np.zeros((3,m.nv));Jr=np.zeros_like(J);mujoco.mj_jacBody(m,d,J,Jr,int(m.body('RR_foot').id));j=J[:,va]
  delta=j.T@np.linalg.solve(j@j.T+1e-6*np.eye(3),err);d.qpos[qa]=np.clip(d.qpos[qa]+np.clip(delta,-.15,.15),ranges[:,0],ranges[:,1])
 mujoco.mj_forward(m,d);points=np.array([d.body(n).xpos for n in feet]);com=d.subtree_com[int(m.body('base_link').id)].copy();hull=ConvexHull(points[:,:2]);equations=hull.equations;margin=float(np.min(-(equations[:,:2]@com[:2]+equations[:,2])/np.linalg.norm(equations[:,:2],axis=1)))
 assert np.array_equal(xyzquat,d.qpos[:7]);assert np.linalg.norm(d.body('piper_umi_nominal_tcp').xpos-ee_before)<1e-8
 rows.append({'time_s':float(z['time'][i]),'RR_original_clearance_mm':float((foot[2]-.028)*1000),'RR_target_error_mm':float(np.linalg.norm(target-d.body('RR_foot').xpos)*1000),'RR_angles_before_rad':before.tolist(),'RR_angles_after_rad':d.qpos[qa].tolist(),'RR_angles_inside_joint_limits':bool(np.all(d.qpos[qa]>=ranges[:,0]) and np.all(d.qpos[qa]<=ranges[:,1])),'foot_clearance_after_mm':dict(zip(feet,((points[:,2]-.028)*1000).tolist())),'all_four_within1mm_plane':bool(np.max(np.abs(points[:,2]-.028))<.001),'static_com_projection_support_margin_mm':margin*1000,'EE_moved_m':float(np.linalg.norm(d.body('piper_umi_nominal_tcp').xpos-ee_before))})
result={'purpose':__doc__,'results':rows,'limitations':'No dynamics, collision sweep, torque feasibility, contact force allocation, disturbance recovery or retrained policy certification. Current camera URDF; old torso/arm setpoints; RR-only point IK. Positive static CoM projection margin is a geometric diagnostic only.'}
(OUT/'tilt_four_contact_kinematics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
