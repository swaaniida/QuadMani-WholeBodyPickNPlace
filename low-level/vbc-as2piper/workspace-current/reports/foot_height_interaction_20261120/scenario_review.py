"""Re-score recorded states and analytic envelopes; no training or new physics rollout."""
from pathlib import Path
import json,numpy as np,mujoco
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
m=mujoco.MjModel.from_xml_path(str(root/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));d=mujoco.MjData(m)
records=[];tcp_errors=[]
for scenario,folder in [('standing_EE64','current_ground64'),('motion_transition36','current_motion36')]:
 p=root/'reports/policy_replay_compare_20261118'/folder;meta=json.loads((p/'metadata.json').read_text());z=np.load(p/'states.npz');j=meta['iterations'].index(45000);qids=[int(m.joint(n).qposadr[0]) for n in meta['dof_names']];gaps=[]
 for i in range(len(z['time'])):
  r=z['root'][i,j];d.qpos[:3]=r[:3];d.qpos[3:7]=r[[6,3,4,5]];d.qpos[qids]=z['q'][i,j];mujoco.mj_forward(m,d)
  gaps.append([max(d.body(n+'_foot').xpos[2]-.028,0) for n in ['FL','FR','RL','RR']]);tcp_errors.append(np.linalg.norm(d.body('piper_umi_nominal_tcp').xpos-z['ee'][i,j]))
 h=np.array(gaps);norm=np.linalg.norm(h,axis=-1);time=z['time'];target=z['target'][:,j]
 if 'commands' in z:
  cmd=z['commands'][:,j];stop=(np.abs(cmd[:,:2])<=.2).all(-1)&(np.abs(cmd[:,2])<=.5)
 else:stop=np.ones(len(time),bool)
 if scenario=='standing_EE64':
  selections={'reset_first_1s':time<1,'initial_hold_1_3s':(time>=1)&(time<=3),'high_EE':(time>=3)&(target[:,2]>.5),'middle_EE':(time>=3)&(target[:,2]>.16)&(target[:,2]<=.5),'ground_EE':(time>=3)&(target[:,2]<=.04),'ground_hold_55_57s':(time>=55)&(time<=57)}
 else:
  switching=(np.diff(stop.astype(int),prepend=int(stop[0]))!=0);post_stop=np.zeros(len(time),bool)
  for i in np.where(switching&stop)[0]:post_stop|=(time>=time[i])&(time<time[i]+.5)
  selections={'walking_command':~stop,'stopped_command':stop&(time>=1),'first_0_5s_after_stop_mask':post_stop&stop,'final_stop_35_36s':time>=35}
 for name,sel in selections.items():
  if not sel.any():continue
  raw=norm*stop;v=raw[sel];records.append({'scenario':scenario,'condition':name,'representative_envs':1,'samples':int(sel.sum()),'duration_s':float(sel.sum()*.04),'L2_height_mean_mm':float(norm[sel].mean()*1000),'L2_height_p95_mm':float(np.quantile(norm[sel],.95)*1000),'stop_fraction':float(stop[sel].mean()),'lambda_values':{str(lam):{'cost_mean':float(lam*v.mean()),'cost_p95':float(np.quantile(lam*v,.95)),'cost_max':float((lam*v).max())} for lam in [.25,.5,1,2,4]}})
# Eight-replica real records, separate high and ground targets, exact saved foot xyz.
p=root/'reports/crouch_cause_audit_20261120/current70N_32s';meta=json.loads((p/'metadata.json').read_text());z=np.load(p/'diagnostics.npz');a=z['physics'];time=(np.arange(len(a))+1)*.02;h=np.maximum(a[:,:,25:37].reshape(*a.shape[:2],4,3)[...,2]-.028,0);norm=np.linalg.norm(h,axis=-1)
for name,sel in [('high_EE',(time>=2.2)&(a[:,0,9]>.5)),('middle_EE',(time>=2.2)&(a[:,0,9]>.16)&(a[:,0,9]<=.5)),('ground_EE',(time>=2.2)&(a[:,0,9]<=.16))]:
 if not sel.any():continue
 w=z['weighted_rewards'][sel];v=norm[sel];positive=np.maximum(w,0).sum(-1).mean();negative=-np.minimum(w,0).sum(-1).mean();records.append({'scenario':'measured_8env32s','condition':name,'replicas':8,'duration_s_per_env':float(sel.sum()*.02),'existing_negative_cost_mean':float(negative),'L2_height_mean_mm':float(v.mean()*1000),'lambda_values':{str(lam):{'cost_mean':float((lam*v).mean()),'cost_p95':float(np.quantile(lam*v,.95)),'share_of_new_negative_cost':float((lam*v).mean()/(negative+(lam*v).mean()))} for lam in [.25,.5,1,2,4]}})
# Envelopes, NOT measured push outcomes: formula cannot selectively exempt recovery steps.
synthetic=[]
for name,h in [('four_feet_1mm',[.001]*4),('one_foot_20mm',[0,0,0,.02]),('one_foot_50mm',[0,0,0,.05]),('one_foot_80mm',[0,0,0,.08]),('two_feet_80mm',[.08,0,0,.08]),('four_feet_150mm',[.15]*4)]:
 raw=float(np.linalg.norm(h));synthetic.append({'condition':name,'height_m':h,'lambda_values':{str(lam):lam*raw for lam in [.25,.5,1,2,4]}})
result={'recorded_scenarios':records,'FK_TCP_max_error_m':float(max(tcp_errors)),'analytic_envelopes_not_rollout':synthetic,'recommended_initial_scale':-.5,'recommendation_status':'Conservative engineering candidate, not an empirically proven optimal training scale','GPU_test':'Skipped: nvidia-smi could not verify available GPU memory (Insufficient Permissions); existing shared workload protected.','limitations':['No push recovery raw foot trajectory found for current policy in inspected records. Push envelopes are analytic, not measured recovery.','No new physics rollout/optimizer or code/config changes.','Plane surface gap only. Rough geometric reference remains unresolved.']}
assert max(tcp_errors)<1e-5,max(tcp_errors)
(out/'scenario_review.json').write_text(json.dumps(result,indent=2))
for row in records:print(row['scenario'],row['condition'],'n',row.get('samples','8env'),'mean gap mm',round(row['L2_height_mean_mm'],2),'lambda .5',row['lambda_values']['0.5'])
