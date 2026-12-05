"""Original VBC vs AS2 reward accounting from recorded samples. No training."""
from pathlib import Path
import json,csv,numpy as np
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
scales=json.loads((root/'reports/b1_contact_audit_20261111/flat_normal/result.json').read_text())['scales'];sources=json.loads((root/'reports/previous200N_vs_current70N_20261118/sources.json').read_text());models={k:[] for k in ['B1_original','AS2_70','AS2_200_relabel']};condition=[]
def summarize(w):
 positive=np.maximum(w,0).sum(-1).mean();negative=-np.minimum(w,0).sum(-1).mean();absolute=np.abs(w).sum(-1).mean();terms={}
 for j,k in enumerate(scales):
  val=w[...,j];neg=-np.minimum(val,0).mean();terms[k]={'weighted_mean':float(val.mean()),'absolute_contribution_share':float(np.abs(val).mean()/absolute),'negative_cost_share':float(neg/negative) if negative else 0,'negative_cost_mean':float(neg)}
 return {'positive_mean':float(positive),'negative_mean':float(negative),'net_mean':float(w.sum(-1).mean()),'absolute_mean':float(absolute),'terms':terms}
for terrain in ['flat','rough']:
 z=np.load(root/f'reports/b1_contact_audit_20261111/{terrain}_normal/samples.npz');w=np.stack([z[k.replace('/','__')][100:]*s for k,s in scales.items()],axis=-1).astype(float);models['B1_original'].append(w)
 for j,n in enumerate(['stand','forward','turn','forward_turn']):condition.append({'model':'B1_original','terrain':terrain,'condition':n,**summarize(w[:,j*8:(j+1)*8])})
 s=next(s for s in sources if s['model']=='current70N_45k' and s['terrain']==terrain);z=np.load(Path(s['result']).with_name('samples.npz'));w=np.stack([z[k.replace('/','__')]*s for k,s in scales.items()],axis=-1).astype(float)
 for label in ['AS2_70','AS2_200_relabel']:
  value=w.copy()
  if label=='AS2_200_relabel':
   f=z['physics'][...,9:13];raw70=z['leg__feet_contact_forces'];raw200=np.maximum(f-200,0).sum(-1)*(raw70>0);value[...,list(scales).index('leg/feet_contact_forces')]=raw200*scales['leg/feet_contact_forces']
  models[label].append(value)
  for j,n in enumerate(['stand','forward','turn','forward_turn']):condition.append({'model':label,'terrain':terrain,'condition':n,**summarize(value[:,j*8:(j+1)*8])})
aggregate={label:summarize(np.concatenate(w,axis=1)) for label,w in models.items()};result={'method':'Each model: flat/rough x stand/forward/turn/combined, 8env/group,38seconds after warmup; equal sample counts. Leg+arm raw weighted rewards before /100; aggregate descriptive, not PPO objective/gradient shares. B1 and AS2 differ in robot/task. AS2_200 relabels identical70-policy states only.','aggregate':aggregate,'conditions':condition,'config_modified':False}
(out/'vbc_reward_comparison.json').write_text(json.dumps(result,indent=2))
rows=[]
for label,m in aggregate.items():
 for term,v in m['terms'].items():rows.append({'model':label,'term':term,**v})
with (out/'vbc_reward_contributions.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
for label,m in aggregate.items():
 print(label,'positive',round(m['positive_mean'],4),'negative',round(m['negative_mean'],4),'net',round(m['net_mean'],4),'abs',round(m['absolute_mean'],4))
 for k in ['leg/feet_contact_forces','leg/tracking_contacts_shaped_force','leg/tracking_contacts_shaped_vel','leg/feet_height','leg/base_height','leg/torques','leg/feet_drag','leg/work','leg/hip_pos','leg/stand_still','leg/walking_dof','arm/tracking_ee_world']:
  x=m['terms'][k];print(k,round(x['weighted_mean'],5),'abs%',round(x['absolute_contribution_share']*100,2),'negative%',round(x['negative_cost_share']*100,2))
