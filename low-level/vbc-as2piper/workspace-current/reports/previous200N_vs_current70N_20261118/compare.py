from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
old=ROOT/'low-level-as2piper-head-orin-nocontact/experiments/contact_force_ablation'
new=ROOT/'low-level-as2piper-head-orin-deploy/experiments/contact_force_ablation'
models=[('previous200N_20k',old,20000,'20261112'),('previous200N_30k',old,30000,'20261113'),('previous200N_45k',old,45000,'20261114'),('current70N_45k',new,45000,'20261118')]
rows=[];allmetrics=[];sources=[]
for label,base,iteration,date in models:
 for terrain in ['flat','rough']:
  folder=base/f'evaluations/{"B70" if label.startswith("current") else "B"}_iter{iteration}_{terrain}_{date}'
  r=json.loads((folder/'result.json').read_text());a=np.load(folder/'samples.npz')['physics'];assert np.isfinite(a).all()
  assert r['seconds']==40 and r['seed']==1 and r['optimizer_steps']==0
  sources.append({'model':label,'terrain':terrain,'result':str(folder/'result.json'),'checkpoint':r['checkpoint'],'sha256':r['checkpoint_sha256'],'source_sha256':r['source_sha256'],'protocol':r['protocol']})
  for j,(condition,m) in enumerate(r['metrics'].items()):
   contact=a[:,j*8:(j+1)*8,9:13]>2
   rows.append({'model':label,'terrain':terrain,'condition':condition,'vx':m['Tracking/vx_mean_m_s'],'vx_rmse':m['Tracking/vx_rmse_m_s'],'vy_rmse':m['Tracking/vy_rmse_m_s'],'yaw':m['Tracking/yaw_mean_rad_s'],'yaw_rmse':m['Tracking/yaw_rmse_rad_s'],'EE_cm':100*m['EE/position_mean_m'],'EE_P95_cm':100*m['EE/position_p95_m'],'failures':m['Reset/failures'],'timeouts':m['Reset/timeouts'],'force_mean':m['Force/norm_mean_N'],'force_P95':m['Force/norm_p95_N'],'force_P99':m['Force/norm_p99_N'],'RR_contact_pct':100*contact[:,:,3].mean(),'RR_mean_N':m['Force/RR_mean_N'],'all4contact_pct':100*contact.all(-1).mean(),'roll_abs_deg':m['RewardRaw/leg/roll']*180/np.pi,'height_MAE_cm':100*m['RewardRaw/leg/base_height'],'hip_sq':m['RewardRaw/leg/hip_pos'],'torques_sq':m['RewardRaw/leg/torques'],'action_rate':m['RewardRaw/leg/action_rate'],'feet_drag':m['RewardRaw/leg/feet_drag']})
   for key,value in m.items():allmetrics.append({'model':label,'terrain':terrain,'condition':condition,'metric':key,'value':value})
for name,table in [('conditions.csv',rows),('all_metrics.csv',allmetrics)]:
 with OUT.joinpath(name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
OUT.joinpath('sources.json').write_text(json.dumps(sources,indent=2))
OUT.joinpath('conditions.json').write_text(json.dumps(rows,indent=2))
aggregates={}
for label,*_ in models:
 subset=[r for r in rows if r['model']==label]
 aggregates[label]={k:float(np.mean([r[k] for r in subset])) for k in subset[0] if k not in ['model','terrain','condition']}
 aggregates[label]['failures']=sum(r['failures'] for r in subset)
OUT.joinpath('aggregates.json').write_text(json.dumps(aggregates,indent=2))
# Matched final 1000 iterations; broad randomized training distributions differ between runs.
training={}
for label,base,run in [('previous200N_45k',old,'as2piper_headpiper_orin_200N_0.18m'),('current70N_45k',new,'as2piper_headpiper_orin_70N_20261115T133137Z')]:
 values=[]
 with (base/'runs'/run/'ablation_metrics.jsonl').open() as f:
  for line in f:
   v=json.loads(line)
   if 44000<=v['iteration']<=44999:values.append(v)
 keys=['Tracking/vx_rmse_m_s','Tracking/yaw_rmse_rad_s','EE/position_mean_m','EE/position_p95_m','Reset/failures','Force/norm_p95_N','Force/norm_p99_N']
 training[label]={'n':len(values),'means':{k:float(np.mean([v[k] for v in values])) for k in keys},'failure_total':sum(v['Reset/failures'] for v in values)}
OUT.joinpath('training_last1000.json').write_text(json.dumps(training,indent=2))
lines=['# 이전 200N 학습과 현재 70N 최종 체크포인트 비교','','## 비교 범위','', '- 이전 200N 20k/30k/45k와 현재 70N 45k의 기존 원시 rollout 재분석. 추가 GPU rollout·학습·설정 변경 없음.', '- Seed 1, 지형별 32환경, 정지/전진/회전/복합 각 8환경, 40초, 처음 2초 제외. 전진 0.4m/s·회전 0.6rad/s·vy=0, DR/외란 OFF, history actor.', '- 평가 구면 command 수열은 같지만 목표 좌표계가 달라 실제 세계 EE 목표는 완전히 같지 않음. 카메라 0.102kg 추가, 팔 목표 slew 3rad/s 및 학습 workspace 확장 등이 함께 바뀌었으므로 threshold 단독 ablation으로 해석 불가.', '- 이전 자료는 학습 당시 URDF hash d0d667…로 평가되었음. 현재 nocontact 폴더의 사후 변경 URDF로 새로 평가한 것이 아님.', '', '## 요약: 8개 지형·명령 조건의 동등 가중 평균','', '|항목|이전 20k|이전 30k|이전 45k|현재 45k|','|---|---:|---:|---:|---:|']
for key,title in [('vx_rmse','vx RMSE(m/s)'),('yaw_rmse','yaw RMSE(rad/s)'),('EE_cm','EE 평균 오차(cm)'),('EE_P95_cm','EE P95 오차(cm)'),('roll_abs_deg','절대 roll 평균(°)'),('height_MAE_cm','몸통 높이 MAE(cm)'),('force_P95','발 접촉력 P95(N)'),('force_P99','발 접촉력 P99(N)'),('torques_sq','명령 torque 제곱합(Nm²)'),('hip_sq','hip 편차 제곱합'),('feet_drag','접촉 시 발 속도 L1 합'),('failures','실패 reset 총합')]:
 lines.append('|'+title+'|'+'|'.join(f'{aggregates[label][key]:.4f}' for label,*_ in models)+'|')
lines+=['','각 조건 RMSE/분위수의 평균이며, 원시 표본 전체를 합쳐 계산한 pooled RMSE/분위수가 아님.','', '## 최종 45k끼리 조건별 비교','', '|지형|조건|vx 평균 이전→현재|vx RMSE|yaw RMSE|EE 평균(cm)|RR 접촉(%)|','|---|---|---:|---:|---:|---:|---:|']
for terrain in ['flat','rough']:
 for cond in ['stand','forward','turn','forward_turn']:
  g=[next(r for r in rows if r['model']==label and r['terrain']==terrain and r['condition']==cond) for label in ['previous200N_45k','current70N_45k']]
  cells=[' → '.join(f'{r[k]:.3f}' for r in g) for k in ['vx','vx_rmse','yaw_rmse','EE_cm','RR_contact_pct']]
  lines.append('|'+terrain+'|'+cond+'|'+'|'.join(cells)+'|')
lines+=['','## 最終判断'.replace('最終判断','판단'),'', '- 현재 45k는 이전 45k보다 과속이 줄었지만 해결되지 않음. 평지 전진 0.6196→0.5899m/s(여전히 +47.5%), rough 0.6151→0.5790m/s(+44.8%).', '- 회전 추종은 전반적으로 개선. 평지 순수 회전 yaw RMSE 0.1010→0.0759rad/s. 몸통 높이 오차도 개선.', '- 중앙 EE 위치 오차는 현재가 더 큼. 특히 rough 이동에서 이전 약 1.56cm→현재 약 2.13~2.26cm. 목표 좌표계/팔 속도 제한/학습 작업영역이 달라 threshold만 원인으로 특정할 수 없음.', '- 정지 오른뒷발 문제는 이전에도 존재. 평지 RR 평균 force norm 0.363→0.296N. 순간 norm>2N 접촉 비율만으로 실물 수직 지지/발 높이를 단정하지 않음. 현재도 해결되지 않음.', '- 8조건 평가 실패 reset은 두 최종 모델 모두 0. 명목 조건에서 쓰러지지 않는 것과 실물 배포 적합성은 별개.', '- 현재는 개선된 속도·자세 지표와 악화된 EE 지표 사이의 교환. 전 항목에서 이전보다 좋다는 결론은 불가. 8조건 평균 vx RMSE는 이전 20k보다 약 5.3% 낮음. 다만 평지 순수 전진은 이전 20k 0.1943보다 현재 0.2016m/s로 높아 조건별 우열은 다름.', '- 정지 RR 지지와 과속이 공통으로 남으므로 어느 최종 모델도 검증만으로 즉시 배포 적합 판정하지 않음.', '', '## 학습 로그 비교','', '- 동일한 마지막 1,000 iteration(44000~44999). DR·외란·EE sampling 포함. 서로 다른 작업범위 분포의 평균이므로 같은 난이도 시험으로 취급하지 않음.', '```json',json.dumps(training,indent=2),'```','','## 산출물','', '- conditions.{json,csv}: 조건별 접촉·속도·EE·roll·높이·torque·hip 비용.', '- all_metrics.csv: 4개 checkpoint × 8조건의 모든 raw/weighted reward 및 물리 지표.', '- sources.json: 각 원시 result 경로 및 checkpoint/source hash. aggregates.json 및 training_last1000.json.', '- 기존 reward/PPO/DR/asset/checkpoint 변경 없음. 기존 B1 baseline 접근·수정 없음.']
OUT.joinpath('REPORT_KO.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(aggregates,indent=2));print(json.dumps(training,indent=2))
