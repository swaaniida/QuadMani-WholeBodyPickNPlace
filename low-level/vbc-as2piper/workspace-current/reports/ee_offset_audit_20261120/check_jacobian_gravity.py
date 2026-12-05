from pathlib import Path
import json,numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
meta=json.loads((OUT/'fixed_base_physx.json').read_text());z=np.load(OUT/'fixed_base_physx.npz');tcp=meta['body_names'].index('piper_umi_nominal_tcp')
model=mujoco.MjModel.from_xml_path(str(ROOT/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));data=mujoco.MjData(model);qa=[int(model.joint(n).qposadr[0]) for n in meta['dof_names']];va=[int(model.joint(n).dofadr[0]) for n in meta['dof_names'][12:18]];body=int(model.body('piper_umi_nominal_tcp').id)
rows=[]
for i,c in enumerate(meta['conditions']):
 rb=z['rigid_body_state'][i];base=rb[0];data.qpos[:3]=base[:3];data.qpos[3:7]=base[[6,3,4,5]];data.qpos[qa]=z['dof'][i];data.qvel[:]=0;data.qacc[:]=0;mujoco.mj_forward(model,data)
 Jp=np.zeros((3,model.nv));Jr=np.zeros_like(Jp);mujoco.mj_jacBody(model,data,Jp,Jr,body);J=np.r_[Jp[:,va],Jr[:,va]];actualJ=z['jacobian_tcp'][i]
 summary=meta['summary_last4s'][i];Kp=800 if c['variant'].startswith('kp800') else 400;drive=Kp*np.array(summary['target_measured_joint_delta_mean_rad']);gravity=data.qfrc_bias[va]
 row={**c,'FK_tcp_vs_physx_error_m':float(np.linalg.norm(data.xpos[body]-rb[tcp,:3])),'jacobian_position_max_absolute_error':float(np.max(abs(J[:3]-actualJ[:3]))),'jacobian_angular_max_absolute_error':float(np.max(abs(J[3:]-actualJ[3:]))),'PhysX_jacobian_singular_values':np.linalg.svd(actualJ,compute_uv=False).tolist(),'drive_spring_torque_from_mean_joint_error_Nm':drive.tolist(),'mujoco_gravity_torque_at_final_pose_Nm':gravity.tolist(),'nonleg_contact_forces_N':{name:float(np.linalg.norm(z['contact_force'][i,j])) for j,name in enumerate(meta['body_names']) if name.startswith('piper') and np.linalg.norm(z['contact_force'][i,j])>.01},'note':'Drive torque proxy omits damping, contact/limit forces; gravity model is diagnostic, not calibrated PiPER feedforward. Camera-removed case uses current MJ mass for gravity and is excluded from mass-accurate torque comparison.'}
 rows.append(row)
 assert row['FK_tcp_vs_physx_error_m']<1e-4
 assert row['jacobian_position_max_absolute_error']<1e-4
 assert row['jacobian_angular_max_absolute_error']<1e-4
(OUT/'jacobian_gravity.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
