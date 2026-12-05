"""Offline reward interaction audit only: no optimizer, physics rollout or config edit."""
from pathlib import Path
import json,hashlib,numpy as np,mujoco
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
base=root/'reports/crouch_cause_audit_20261120';records={}
for name in ['previous200N_32s','current70N_32s']:
 folder=base/name;meta=json.loads((folder/'metadata.json').read_text());z=np.load(folder/'diagnostics.npz');a=z['physics'];w=z['weighted_rewards'].astype(float);time=(np.arange(len(a))+1)*.02
 h=np.maximum(a[:,:,25:37].reshape(*a.shape[:2],4,3)[...,2]-.028,0);gap=np.linalg.norm(h,axis=-1)
 segments={}
 for segment,sel in [('all',time>=2.2),('ground',(time>=2.2)&(a[:,0,9]<=.16)),('high',(time>=2.2)&(a[:,0,9]>.16))]:
  if not sel.any():continue
  v=w[sel];g=gap[sel];terms=meta['diagnostic_terms'];pos=np.maximum(v,0).sum(-1);neg=-np.minimum(v,0).sum(-1);total=v.sum(-1)
  summary={term:{'weighted_mean':float(v[...,j].mean()),'std':float(v[...,j].std())} for j,term in enumerate(terms)}
  rows=[]
  for lam in [1,2,3,4]:
   cost=lam*g;rows.append({'lambda':lam,'cost_mean':float(cost.mean()),'cost_p95':float(np.quantile(cost,.95)),'cost_std':float(cost.std()),'mean_cost_over_original_net':float(cost.mean()/total.mean()),'new_term_share_all_negative_cost':float(cost.mean()/(cost.mean()+neg.mean())),'share_of_existing_EE_reward':float(cost.mean()/summary['arm/tracking_ee_world']['weighted_mean']),'net_negative_fraction':float((total-cost<0).mean()),'leg_negative_fraction':float((v[...,[i for i,t in enumerate(terms) if t.startswith('leg/')]].sum(-1)-cost<0).mean())})
  segments[segment]={'duration_s':float(sel.sum()*.02),'replicas':8,'positive_mean':float(pos.mean()),'negative_cost_mean':float(neg.mean()),'net_mean':float(total.mean()),'net_std':float(total.std()),'existing_terms':summary,'candidate_scales':rows}
 records[name]=segments
# Kinematic diagnostic: change only RR angles; does default-pose reward require lifting?
m=mujoco.MjModel.from_xml_path(str(root/'reports/policy_replay_compare_20261118/current_ground64/render_0.xml'));d=mujoco.MjData(m);rows=[]
for label,folder in [('old','reports/ee_ground_compare_20261114/data_final'),('new','reports/policy_replay_compare_20261118/current_ground64')]:
 folder=root/folder;meta=json.loads((folder/'metadata.json').read_text());z=np.load(folder/'states.npz');j=meta['iterations'].index(45000)
 qids=[int(m.joint(n).qposadr[0]) for n in meta['dof_names']];qa=np.array([int(m.joint('RR_'+n+'_joint').qposadr[0]) for n in ['hip','thigh','calf']]);va=np.array([int(m.joint('RR_'+n+'_joint').dofadr[0]) for n in ['hip','thigh','calf']]);ids=[meta['dof_names'].index('RR_'+n+'_joint') for n in ['hip','thigh','calf']];limits=np.array([m.jnt_range[m.joint('RR_'+n+'_joint').id] for n in ['hip','thigh','calf']]);tcp=m.body('piper_umi_nominal_tcp').id;foot=m.body('RR_foot').id;default=np.tile([0,.8,-1.6],4)
 for t in [12,15,18,21,24,27]:
  i=np.argmin(np.abs(z['time']-t));r=z['root'][i,j];d.qpos[:3]=r[:3];d.qpos[3:7]=r[[6,3,4,5]];d.qpos[qids]=z['q'][i,j];mujoco.mj_forward(m,d);p=d.xpos[foot].copy();target=p.copy();target[2]=.028;ee=d.xpos[tcp].copy();qbefore=d.qpos[qids[:12]].copy()
  for _ in range(100):
   mujoco.mj_forward(m,d);e=target-d.xpos[foot]
   if np.linalg.norm(e)<1e-6:break
   jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jacBody(m,d,jp,jr,foot);J=jp[:,va];dq=J.T@np.linalg.solve(J@J.T+1e-6*np.eye(3),e);d.qpos[qa]=np.clip(d.qpos[qa]+np.clip(dq,-.1,.1),limits[:,0],limits[:,1])
  mujoco.mj_forward(m,d);qafter=d.qpos[qids[:12]];before=np.exp(-.05*np.abs(qbefore-default).sum());after=np.exp(-.05*np.abs(qafter-default).sum())
  rows.append({'model':label,'time_s':float(z['time'][i]),'original_RR_gap_mm':float(max(p[2]-.028,0)*1000),'RR_target_residual_mm':float(np.linalg.norm(target-d.xpos[foot])*1000),'stand_still_before':float(before),'stand_still_after':float(after),'stand_still_gain_after_lowering_RR':float(after-before),'EE_displacement_m':float(np.linalg.norm(ee-d.xpos[tcp]))})
# Analytic examples, not measured disturbances.
examples=[]
for lam in [1,2,4]:
 for mm in [20,30,50,80]:
  cost=lam*mm/1000
  examples.append({'lambda':lam,'single_foot_gap_mm':mm,'instant_cost_before_div100':cost,'constant_gap_0_2s_undiscounted_after_div100':cost*10/100,'constant_gap_0_2s_discounted_gamma099_after_div100':cost/100*sum(.99**k for k in range(10)),'constant_gap_1s_undiscounted_after_div100':cost*50/100})
ee=records['current70N_32s']['ground']['existing_terms']['arm/tracking_ee_world']['weighted_mean'];equivalence=[]
for lam in [1,2,4]:
 for decrease in [.01,.02,.05]:
  gain=lam*decrease;equivalence.append({'lambda':lam,'single_foot_gap_reduction_m':decrease,'instant_reward_gain':gain,'additional_EE_L1_error_m_with_same_instant_EE_loss_at_reference':float(-.5*np.log(1-gain/ee))})
result={'measured_old_rollout':records,'RR_kinematic_only':rows,'analytic_recovery_examples_not_rollouts':examples,'analytic_EE_tradeoff_not_measured_policy_response':equivalence,'recommendation':{'previous_lambda4':'Not sufficiently justified as a safe default by cross-policy state-score break-even.','conservative_initial_lambda':2.,'applied':False,'limitations':['No retraining or new dynamic rollout.','No guarantee of zero adverse effect.','Rough distance must be corrected before activation.','Existing measured behavior used rmax .80; rmax .65 learning response unknown.']}}
(out/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps({'current_ground':records['current70N_32s']['ground']['candidate_scales'],'RR_standstill_gain_range':{model:[min(x['stand_still_gain_after_lowering_RR'] for x in rows if x['model']==model),max(x['stand_still_gain_after_lowering_RR'] for x in rows if x['model']==model)] for model in ['old','new']},'RR_max_residual_mm':max(x['RR_target_residual_mm'] for x in rows)},indent=2))
