from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
rows=[];rewards=[];proof={}
for name,threshold in [('previous200N_32s',200),('current70N_32s',70)]:
 folder=OUT/name;meta=json.loads((folder/'metadata.json').read_text());z=np.load(folder/'diagnostics.npz');a=z['physics'];w=z['weighted_rewards'];terms=meta['diagnostic_terms'];assert a.shape[1]==8;assert np.isfinite(a).all() and np.isfinite(w).all()
 time=(np.arange(len(a))+1)*.02
 x,y,qz,qw=np.moveaxis(a[:,:,3:7],-1,0);pitch=np.degrees(np.arcsin(np.clip(2*(qw*y-qz*x),-1,1)))
 forces=a[:,:,13:25].reshape(len(a),8,4,3);norm=np.linalg.norm(forces,axis=-1);fz=np.maximum(forces[:,:,:,2],0)
 names=meta['diagnostic_feet_names'];front=[i for i,n in enumerate(names) if n.startswith(('FL','FR'))];rear=[i for i,n in enumerate(names) if n.startswith(('RL','RR'))];assert len(front)==len(rear)==2
 cost={T:np.maximum(norm-T,0).sum(-1)*-.001 for T in [40,70,100,120,150,200]}
 real=w[:,:,terms.index('leg/feet_contact_forces')]
 # Exact comparison after the two-second reset gate is open, no failed resets in final policies.
 selected=time>2.2
 error=float(np.max(np.abs(real[selected]-cost[threshold][selected])));assert error<2e-5,error
 proof[name]={'reward_reconstruction_max_error_before_div100':error,'foot_names':names,'source_sha256':meta['source_sha256'],'checkpoint':meta['checkpoints'][0]}
 for segment,sel in [('all',(time>=2.2)),('ground',(time>=2.2)&(a[:,0,9]<=.16)),('deepground',(time>=2.2)&(a[:,0,9]<=.04)),('far_ground',(time>=22)&(time<=25)),('near_ground',(time>=25)&(time<=28))]:
  if not sel.any():continue
  nf=norm[sel];f=fz[sel];p=pitch[sel]
  row={'model':name,'threshold':threshold,'segment':segment,'replicas':8,'pitch_nose_down_mean_deg':float(p.mean()),'pitch_nose_down_p95_deg':float(np.quantile(p,.95)),'height_mean_cm':float(a[sel,:,2].mean()*100),'EE_error_mean_cm':float(np.linalg.norm(a[sel,:,7:10]-a[sel,:,10:13],axis=-1).mean()*100),'front_Fz_mean_N':float(f[:,:,front].sum(-1).mean()),'rear_Fz_mean_N':float(f[:,:,rear].sum(-1).mean()),'front_Fz_pooled_share':float(f[:,:,front].sum()/max(f.sum(),1e-9)),'force_norm_mean_N':float(nf.mean()),'force_norm_p95_N':float(np.quantile(nf,.95)),'force_norm_p99_N':float(np.quantile(nf,.99)),'any_foot_gt70_fraction':float((nf>70).any(-1).mean()),'any_foot_gt200_fraction':float((nf>200).any(-1).mean())}
  for T,v in cost.items():row['force_reward_at_'+str(T)+'_mean']=float(v[sel].mean())
  for i,n in enumerate(names):row[n+'_norm_mean_N']=float(nf[:,:,i].mean());row[n+'_positive_Fz_mean_N']=float(f[:,:,i].mean())
  rows.append(row)
  for j,term in enumerate(terms):rewards.append({'model':name,'segment':segment,'term':term,'weighted_mean_before_div100':float(w[sel,:,j].mean())})
OUT.joinpath('force_summary.json').write_text(json.dumps(rows,indent=2));OUT.joinpath('force_reconstruction.json').write_text(json.dumps(proof,indent=2));OUT.joinpath('reward_summary.json').write_text(json.dumps(rewards,indent=2))
for filename,data in [('force_summary.csv',rows),('reward_summary.csv',rewards)]:
 with OUT.joinpath(filename).open('w') as f:
  writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
print(json.dumps([r for r in rows if r['segment']=='ground'],indent=2))
print('Relevant weighted rewards:')
print(json.dumps([r for r in rewards if r['segment']=='ground' and r['term'] in ['leg/feet_contact_forces','leg/base_height','leg/stand_still','leg/roll','leg/torques','arm/tracking_ee_world']],indent=2))
