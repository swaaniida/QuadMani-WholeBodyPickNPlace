"""Fixed-policy force-threshold relabeling; no simulation or optimizer."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent;sources=json.loads((root/'reports/previous200N_vs_current70N_20261118/sources.json').read_text());rows=[]
for s in sources:
 if s['model']!='current70N_45k':continue
 z=np.load(Path(s['result']).with_name('samples.npz'));f=z['physics'][:,:,9:13];raw70=z['leg__feet_contact_forces'];p70=np.maximum(f-70,0).sum(-1)
 assert np.max(np.abs(raw70[raw70>0]-p70[raw70>0]))<1e-3
 # For any state with positive 200N excess, 70N excess is positive too.
 # Therefore raw70>0 recovers the reset gate exactly where 200N can cost anything.
 raw200=np.maximum(f-200,0).sum(-1)*(raw70>0)
 for j,name in enumerate(['stand','forward','turn','forward_turn']):
  sl=slice(j*8,(j+1)*8);v=f[:,sl];v70=raw70[:,sl]*.001;v200=raw200[:,sl]*.001
  rows.append({'terrain':s['terrain'],'condition':name,'frames':len(v),'replicas':8,'force_P99_N':float(np.quantile(v,.99)),'foot_time_fraction_gt70':float((v>70).mean()),'foot_time_fraction_gt200':float((v>200).mean()),'fraction_env_steps_any_gt70':float((v>70).any(-1).mean()),'fraction_env_steps_any_gt200':float((v>200).any(-1).mean()),'actual70_mean_cost':float(v70.mean()),'relabeled200_mean_cost':float(v200.mean()),'physics_state_unchanged':True,'reset_gate_preserved':True})
result={'method':'Current70N fixed-policy saved40s evaluations, initial2s already excluded in samples (1900frames); reset reward gate preserved via raw70. Other changes held fixed by relabeling, but no behavior change/training response measured.','rows':rows,'static_examples':{'weight_N':229.8516400512418,'four_support_average_N':229.8516400512418/4,'two_support_average_N':229.8516400512418/2,'two_support_cost70':.001*2*(229.8516400512418/2-70),'two_support_cost200':0},'recommendation':'200N as initial WBC impact-tail threshold; keep contact/proximity objectives separate. Not hardware force certification.','limitations':['Historical200N and70N policies differ in workspace/frame/camera/armfilter; performance differences cannot isolate threshold effect.','Recorded nominal eval no DR/push.','Rough PhysX net force aggregate limitations; do not treat absolute force as calibrated physical sensing.','No config edits, training or new dynamics.']}
(out/'analysis.json').write_text(json.dumps(result,indent=2));print(json.dumps(rows,indent=2))
