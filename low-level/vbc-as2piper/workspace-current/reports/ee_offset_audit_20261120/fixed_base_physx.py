"""Diagnostic fixture: fixed base, saved torso/arm poses, original PhysX arm IK.
No policy/optimizer, no modifications to training source/config/assets.
"""
from pathlib import Path
import json,math,sys
import isaacgym
from isaacgym import gymapi,gymtorch,gymutil
from isaacgym.torch_utils import orientation_error
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
manifest=json.loads((ROOT/'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation/runs/as2piper_headpiper_orin_70N_20261115T133137Z/manifest.json').read_text());cfg=manifest['env']
asset_path=ROOT/'low-level-as2piper-head-orin-deploy/resources/robots/as2piper/urdf/as2piper_head_orin_training.urdf'
folders={'previous_pose':ROOT/'reports/ee_ground_compare_20261114/data_final','current_pose':ROOT/'reports/policy_replay_compare_20261118/current_ground64'}
variants=['native400_slew3','native400_no_slew_old_velocity5','kp800_slew3','position_only400_slew3','camera_removed400_slew3','alternate_ik_seed400_slew3']
gym=gymapi.acquire_gym();params=gymapi.SimParams();gymutil.parse_sim_config(cfg['sim'],params);params.dt=.005;params.up_axis=gymapi.UP_AXIS_Z;params.gravity=gymapi.Vec3(0,0,-9.81);params.use_gpu_pipeline=True;params.physx.use_gpu=True
sim=gym.create_sim(0,-1,gymapi.SIM_PHYSX,params);assert sim is not None
try:
 plane=gymapi.PlaneParams();plane.normal=gymapi.Vec3(0,0,1);plane.static_friction=cfg['terrain']['static_friction'];plane.dynamic_friction=cfg['terrain']['dynamic_friction'];plane.restitution=cfg['terrain']['restitution'];gym.add_ground(sim,plane)
 opts=gymapi.AssetOptions()
 for key in ['default_dof_drive_mode','collapse_fixed_joints','replace_cylinder_with_capsule','flip_visual_attachments','density','angular_damping','linear_damping','max_angular_velocity','max_linear_velocity','armature','thickness','disable_gravity']:setattr(opts,key,cfg['asset'][key])
 opts.fix_base_link=True;opts.use_mesh_materials=True
 asset=gym.load_asset(sim,str(asset_path.parent),asset_path.name,opts);assert asset is not None
 previous_asset_path=ROOT/'github-export/low-level/vbc-as2piper/low-level-as2piper-head-orin-nocontact/resources/robots/as2piper/urdf/as2piper_head_orin_training.urdf'
 previous_asset=gym.load_asset(sim,str(previous_asset_path.parent),previous_asset_path.name,opts)
 assert gym.get_asset_dof_names(previous_asset)==gym.get_asset_dof_names(asset)
 assert gym.get_asset_rigid_body_names(previous_asset)==gym.get_asset_rigid_body_names(asset)
 nd=gym.get_asset_dof_count(asset);nb=gym.get_asset_rigid_body_count(asset);names=gym.get_asset_dof_names(asset);body_names=gym.get_asset_rigid_body_names(asset);tcp=body_names.index('piper_umi_nominal_tcp')
 envs=[];actors=[];start=[];targets=[];orn=[];conditions=[];origins=[];base_poses=[]
 for pose_name,folder in folders.items():
  z=np.load(folder/'states.npz');i=int(np.argmin(abs(z['time']-55.5)));root=z['root'][i,3];q=z['q'][i,3];target=z['target'][i,3];quat=z['target_quat'][i,3]
  for variant in variants:
   env=gym.create_env(sim,gymapi.Vec3(-1,-1,0),gymapi.Vec3(1,1,2),4);origin=gym.get_env_origin(env);pose=gymapi.Transform();pose.p=gymapi.Vec3(*root[:3].tolist());pose.r=gymapi.Quat(*root[3:7].tolist());selected_asset=previous_asset if variant.startswith('camera_removed') else asset;actor=gym.create_actor(env,selected_asset,pose,'robot',len(envs),cfg['asset']['self_collisions'],0)
   props=gym.get_asset_dof_properties(selected_asset);props['driveMode'][:]=gymapi.DOF_MODE_POS;props['stiffness'][:]=400.;props['damping'][:]=40.;props['velocity'][12:18]=5. if 'old_velocity5' in variant else 3.
   if 'kp800' in variant:props['stiffness'][12:18]=800.
   gym.set_actor_dof_properties(env,actor,props)
   initial_q=q.copy()
   if variant.startswith('alternate_ik_seed'):
    body_label='previous200N' if pose_name=='previous_pose' else 'current70N'
    fits=json.loads((OUT/'frozen_ik.json').read_text())['results']
    fit=min([r for r in fits if r['body_pose']==body_label and r['test']=='three_seed_bounded_six_dimensional_search'],key=lambda r:abs(r['time_s']-55.5))
    initial_q[12:18]=fit['final_joint_rad']
   envs.append(env);actors.append(actor);start.append(initial_q);targets.append(target.copy());orn.append(quat.copy());conditions.append({'pose':pose_name,'variant':variant});origins.append([origin.x,origin.y,origin.z]);base_poses.append(root.copy())
 E=len(envs);gym.prepare_sim(sim)
 state=gymtorch.wrap_tensor(gym.acquire_dof_state_tensor(sim)).view(E,nd,2);rb=gymtorch.wrap_tensor(gym.acquire_rigid_body_state_tensor(sim)).view(E,nb,13);jac=gymtorch.wrap_tensor(gym.acquire_jacobian_tensor(sim,'robot'));contact=gymtorch.wrap_tensor(gym.acquire_net_contact_force_tensor(sim)).view(E,nb,3)
 assert jac.shape[1]==nb-1,(jac.shape,nb)
 device=state.device;start_t=torch.tensor(np.array(start),device=device);target_t=torch.tensor(np.array(targets),device=device,dtype=torch.float);orn_t=torch.tensor(np.array(orn),device=device,dtype=torch.float)
 state[:,:,0]=start_t;state[:,:,1]=0;gym.set_dof_state_tensor(sim,gymtorch.unwrap_tensor(state));last=start_t[:,12:18].clone();all_targets=start_t.clone();gym.set_dof_position_target_tensor(sim,gymtorch.unwrap_tensor(all_targets))
 lower=torch.tensor(gym.get_asset_dof_properties(asset)['lower'][12:18].copy(),device=device);upper=torch.tensor(gym.get_asset_dof_properties(asset)['upper'][12:18].copy(),device=device)
 gym.simulate(sim);gym.fetch_results(sim,True)
 gym.refresh_rigid_body_state_tensor(sim)
 reference=torch.tensor(np.array(base_poses)[:,:3],device=device,dtype=torch.float)
 frame_translation=rb[:,0,:3]-reference
 target_t=target_t+frame_translation
 assert torch.max(frame_translation.abs())<.001,frame_translation
 rows=[];clipping=[];diagnostics=[]
 with torch.no_grad():
  for k in range(600):
   gym.refresh_dof_state_tensor(sim);gym.refresh_rigid_body_state_tensor(sim);gym.refresh_jacobian_tensors(sim);gym.refresh_net_contact_force_tensor(sim)
   ee=rb[:,tcp,:3];qee=rb[:,tcp,3:7];J=jac[:,tcp-1,:,12:18]
   err=torch.cat([target_t-ee,orientation_error(orn_t,qee/qee.norm(dim=-1,keepdim=True))],dim=1);JT=J.transpose(1,2);delta=(JT@torch.linalg.solve(J@JT+.05**2*torch.eye(6,device=device)[None],err[:,:,None])).squeeze(-1)
   posonly=[j for j,c in enumerate(conditions) if c['variant'].startswith('position_only')]
   P=J[posonly,:3];delta[posonly]=(P.transpose(1,2)@torch.linalg.solve(P@P.transpose(1,2)+.05**2*torch.eye(3,device=device)[None],err[posonly,:3,None])).squeeze(-1)
   desired=torch.clamp(state[:,12:18,0]+delta,lower,upper);clip=(desired-last).abs()>.060001;command=last+torch.clamp(desired-last,-.06,.06)
   for j,c in enumerate(conditions):
    if 'no_slew' in c['variant']:command[j]=desired[j];clip[j]=False
   last=command.clone();all_targets[:]=start_t;all_targets[:,12:18]=command;gym.set_dof_position_target_tensor(sim,gymtorch.unwrap_tensor(all_targets))
   for sub in range(4):gym.simulate(sim);gym.fetch_results(sim,True)
   gym.refresh_dof_state_tensor(sim);gym.refresh_rigid_body_state_tensor(sim);gym.refresh_net_contact_force_tensor(sim)
   e=target_t-rb[:,tcp,:3];ang=2*torch.acos((orn_t*rb[:,tcp,3:7]).sum(-1).abs().clamp(0,1))*180/np.pi
   rows.append(torch.cat([e,ang[:,None],state[:,12:18,0],(command-state[:,12:18,0]),torch.linalg.svdvals(J)],dim=1).cpu().numpy());clipping.append(clip.cpu().numpy())
   if k%100==99:print('fixed-base diagnostics',k+1,'/600',flush=True)
  gym.refresh_jacobian_tensors(sim);gym.refresh_rigid_body_state_tensor(sim);gym.refresh_dof_state_tensor(sim)
  final={'dof':state[:,:,0].cpu().numpy(),'rigid_body_state':rb.cpu().numpy(),'jacobian_tcp':jac[:,tcp-1,:,12:18].cpu().numpy(),'contact_force':contact.cpu().numpy(),'target':target_t.cpu().numpy(),'base_pose':np.array(base_poses),'origins':np.array(origins)}
 data=np.asarray(rows);clip=np.asarray(clipping);summary=[]
 for j,c in enumerate(conditions):
  a=data[400:,j];summary.append({**c,'mean_error_cm':float(np.linalg.norm(a[:,:3],axis=-1).mean()*100),'signed_error_cm':(a[:,:3].mean(0)*100).tolist(),'orientation_error_deg':float(a[:,3].mean()),'joint_mean_rad':a[:,4:10].mean(0).tolist(),'target_measured_joint_delta_mean_rad':a[:,10:16].mean(0).tolist(),'smallest_jacobian_singular_value_mean':float(a[:,-1].mean()),'slew_clipped_fraction_last4s':float(clip[400:,j].mean())})
 np.savez_compressed(OUT/'fixed_base_physx.npz',records=data,clipping=clip,**final)
 meta={'conditions':conditions,'summary_last4s':summary,'dof_names':names,'body_names':body_names,'dt':.02,'seconds':12,'asset':str(asset_path),'fixture':'Current camera URDF except camera_removed cases using original pre-camera URDF; identical joint/body topology verified, fixed torso from saved55.5s old/current pose; legs and fingers held at recorded positions; flat plane; no policy/learning. This isolates local arm control at one target, not full-policy locomotion performance.','jacobian_row':'fixed-base rows exclude base; row=tcp_index-1 (floating-base training uses tcp_index)','optimizer_updates':0}
 (OUT/'fixed_base_physx.json').write_text(json.dumps(meta,indent=2));print(json.dumps(summary,indent=2))
finally:gym.destroy_sim(sim)
