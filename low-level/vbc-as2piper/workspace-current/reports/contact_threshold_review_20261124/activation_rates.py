"""Nonzero reward env-step frequencies in archived policy evaluations only."""
from pathlib import Path
import json,csv,numpy as np
root=Path(__file__).resolve().parents[2];out=Path(__file__).resolve().parent
scales=json.loads((root/'reports/b1_contact_audit_20261111/flat_normal/result.json').read_text())['scales'];sources=json.loads((out/'sources.json').read_text()) if (out/'sources.json').exists() else json.loads((root/'reports/previous200N_vs_current70N_20261118/sources.json').read_text());store={label:[] for label in ['B1_original','AS2_70','AS2_200_relabel']};rows=[];contact=[]
def stats(label,w,terrain,condition):
 result=[]
 for j,(term,scale) in enumerate(scales.items()):
  v=w[...,j].ravel();active=v!=0;eff=np.abs(v)>1e-6
  result.append(dict(model=label,terrain=terrain,condition=condition,term=term,scale=scale,env_steps=len(v),nonzero_steps=int(active.sum()),nonzero_fraction=float(active.mean()),positive_fraction=float((v>0).mean()),negative_fraction=float((v<0).mean()),weighted_gt1e6_fraction=float(eff.mean()),weighted_mean=float(v.mean()),conditional_nonzero_abs_mean=float(np.abs(v[active]).mean()) if active.any() else 0))
 return result
for terrain in ['flat','rough']:
 z=np.load(root/f'reports/b1_contact_audit_20261111/{terrain}_normal/samples.npz');w=np.stack([z[k.replace('/','__')][100:]*s for k,s in scales.items()],-1).astype(float);store['B1_original'].append(w)
 for j,n in enumerate(['stand','forward','turn','forward_turn']):
  rows+=stats('B1_original',w[:,j*8:(j+1)*8],terrain,n)
  f=np.linalg.norm(z['sensors'][100:,j*8:(j+1)*8],axis=-1);gate=z['episode_age'][100:,j*8:(j+1)*8]>100
  contact.append(dict(model='B1_original',terrain=terrain,condition=n,threshold=40,input='6D sensor wrench norm (mixed units)',reset_gate_fraction=float(gate.mean()),any_foot_exceeds_fraction=float((f>40).any(-1).mean()),reward_nonzero_fraction=float((w[:,j*8:(j+1)*8,list(scales).index('leg/feet_contact_forces')]!=0).mean())))
 source=next(s for s in sources if s['model']=='current70N_45k' and s['terrain']==terrain);z=np.load(Path(source['result']).with_name('samples.npz'));w=np.stack([z[k.replace('/','__')]*s for k,s in scales.items()],-1).astype(float)
 for label in ['AS2_70','AS2_200_relabel']:
  value=w.copy();f=z['physics'][...,9:13];raw70=z['leg__feet_contact_forces'];th=70
  if label=='AS2_200_relabel':
   th=200;value[...,list(scales).index('leg/feet_contact_forces')]=np.maximum(f-200,0).sum(-1)*(raw70>0)*scales['leg/feet_contact_forces']
  store[label].append(value)
  for j,n in enumerate(['stand','forward','turn','forward_turn']):
   sl=slice(j*8,(j+1)*8);rows+=stats(label,value[:,sl],terrain,n)
   contact.append(dict(model=label,terrain=terrain,condition=n,threshold=th,input='PhysX net contact force norm N',any_foot_exceeds_fraction=float((f[:,sl]>th).any(-1).mean()),reward_nonzero_fraction=float((value[:,sl,list(scales).index('leg/feet_contact_forces')]!=0).mean()),reset_gate_fraction=None))
aggregate=[]
for label,arrays in store.items():aggregate+=stats(label,np.concatenate(arrays,axis=1),'both','all')
result={'definition':'One env-step is one environment at one policy tick (50Hz). Activation here means computed weighted reward !=0, not just nonzero configured scale or mathematical gradient. Additional abs(weighted)>1e-6 frequency provided.','frames':1900,'envs_per_terrain':32,'terrains':2,'env_steps_per_model':121600,'warmup':'B1 samples exclude first100 recorded frames; AS2 files already exclude initial2s.','aggregate':aggregate,'by_condition':rows,'contact_threshold_vs_reward':contact,'limitations':['Original VBC and AS2 differ in robot/goals/reward implementation.','AS2_200 is fixed-state relabeling of 70-policy, not evaluated200-trained policy.','No new training, policy rollout or production edits.']}
(out/'activation_rates.json').write_text(json.dumps(result,indent=2))
for fn,data in [('activation_aggregate.csv',aggregate),('activation_by_condition.csv',rows)]:
 with (out/fn).open('w') as f:wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
for term in scales:
 print(term,*[f"{next(r['nonzero_fraction'] for r in aggregate if r['model']==label and r['term']==term)*100:.4f}%" for label in store])
print('CONTACT DETAIL')
for r in contact:print(r['model'],r['terrain'],r['condition'],round(r['reward_nonzero_fraction']*100,4),'exceed',round(r['any_foot_exceeds_fraction']*100,4))
