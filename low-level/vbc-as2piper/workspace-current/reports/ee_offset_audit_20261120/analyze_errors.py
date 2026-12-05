from pathlib import Path
import json,numpy as np,csv
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
pairs=[('ground64','reports/ee_ground_compare_20261114/data_final','reports/policy_replay_compare_20261118/current_ground64'),('motion36','reports/ee_locomotion_vy0_compare_20261114/data_final','reports/policy_replay_compare_20261118/current_motion36')]
rows=[];phases=[];plateaus=[]
for scenario,old,new in pairs:
 for label,folder in [('previous200N',old),('current70N',new)]:
  folder=ROOT/folder;m=json.loads((folder/'metadata.json').read_text());z=np.load(folder/'states.npz');t=z['time']
  for iteration in [20000,30000,45000]:
   j=m['iterations'].index(iteration);q=z['root'][:,j,3:7];x,y,zz,w=q.T;pitch=np.degrees(np.arcsin(np.clip(2*(w*y-zz*x),-1,1)));e=z['target'][:,j]-z['ee'][:,j]
   for segment,mask in [('all',t>=2),('ground',(t>=2)&(z['target'][:,j,2]<=.16)),('high',(t>=2)&(z['target'][:,j,2]>.16))]:
    if not mask.any():continue
    row={'scenario':scenario,'model':label,'iteration':iteration,'segment':segment,'replicas':1,'ee_mean_cm':float(np.linalg.norm(e[mask],axis=-1).mean()*100),'ee_p95_cm':float(np.quantile(np.linalg.norm(e[mask],axis=-1),.95)*100),'signed_target_minus_actual_cm':(e[mask].mean(0)*100).tolist(),'absolute_xyz_error_cm':(np.abs(e[mask]).mean(0)*100).tolist(),'pitch_mean_deg':float(pitch[mask].mean()),'body_height_cm':float(z['root'][mask,j,2].mean()*100),'orientation_mean_deg':float(z['orientation_error_deg'][mask,j].mean())};rows.append(row)
   if iteration==45000:
    for phase in range(1,len(m['knots'])):
     mask=(z['phase']==phase)&(t>=2)
     if not mask.any():continue
     phases.append({'scenario':scenario,'model':label,'phase':phase,'phase_label':m['knots'][phase][3],'time_start':float(t[mask].min()),'time_end':float(t[mask].max()),'mean_error_cm':float(np.linalg.norm(e[mask],axis=-1).mean()*100),'signed_error_cm':(e[mask].mean(0)*100).tolist(),'pitch_mean_deg':float(pitch[mask].mean()),'orientation_mean_deg':float(z['orientation_error_deg'][mask,j].mean()),'joint2_mean':float(z['q'][mask,j,13].mean()),'joint4_limit_fraction':float((np.abs(z['q'][mask,j,15])>1.7453292-.02).mean())})
    if scenario=='ground64':
     for start,end,name in [(1,3,'initial_hold'),(55,57,'ground_hold_55_57')]:
      mask=(t>=start)&(t<=end);err=e[mask];actual=z['ee'][mask,j]
      plateaus.append({'model':label,'segment':name,'mean_error_cm':float(np.linalg.norm(err,axis=-1).mean()*100),'signed_error_cm':(err.mean(0)*100).tolist(),'actual_xyz_std_mm':(actual.std(0)*1000).tolist(),'target_range_mm':(np.ptp(z['target'][mask,j],axis=0)*1000).tolist(),'joint_means_rad':z['q'][mask,j,12:18].mean(0).tolist(),'root_mean':z['root'][mask,j,:3].mean(0).tolist()})
OUT.joinpath('segments.json').write_text(json.dumps(rows,indent=2));OUT.joinpath('phases.json').write_text(json.dumps(phases,indent=2));OUT.joinpath('holds.json').write_text(json.dumps(plateaus,indent=2))
# Evaluation mean over all eight replicas from stored metrics, not only the displayed representative.
all8=[]
for scenario,old,new in pairs:
 for model,folder in [('previous200N',old),('current70N',new)]:
  m=json.loads((ROOT/folder/'metadata.json').read_text())
  for it in [20000,30000,45000]:all8.append({'scenario':scenario,'model':model,'iteration':it,**m['metrics'][str(it)]})
OUT.joinpath('all8_metrics.json').write_text(json.dumps(all8,indent=2))
print(json.dumps([r for r in rows if r['iteration']==45000],indent=2));print(json.dumps(plateaus,indent=2))
