from pathlib import Path
import json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
rows=[]
for scenario,old,new in [('ground64',ROOT/'reports/ee_ground_compare_20261114/data_final',OUT/'current_ground64'),('motion36_vy0',ROOT/'reports/ee_locomotion_vy0_compare_20261114/data_final',OUT/'current_motion36')]:
 for model,folder,it in [('이전 200N 20k',old,20000),('이전 200N 30k',old,30000),('이전 200N 45k',old,45000),('현재 70N 20k',new,20000),('현재 70N 30k',new,30000),('현재 70N 45k',new,45000)]:
  meta=json.loads((folder/'metadata.json').read_text());j=meta['iterations'].index(it);row={'scenario':scenario,'model':model,**meta['metrics'][str(it)]}
  if scenario=='motion36_vy0':
   x=np.load(folder/'states.npz')['all_env_errors'][100:,j*8:(j+1)*8]
   row.update(vx_RMSE=float(np.sqrt((x[:,:,5]**2).mean())),vy_RMSE=float(np.sqrt((x[:,:,6]**2).mean())),yaw_RMSE=float(np.sqrt((x[:,:,7]**2).mean())))
  rows.append(row)
OUT.joinpath('comparison.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
fields=list(dict.fromkeys(k for r in rows for k in r))
with OUT.joinpath('comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
lines=['# 이전 trajectory 그대로: 200N / 70N 3D 정책 비교','','## 열기','', '- 이동 36초: http://localhost:8774/comparison_20261118/?scenario=motion36_vy0', '- 정지 64초: http://localhost:8774/comparison_20261118/?scenario=ground64', '- 서버 없이 열기: `reports/ee_ground_compare_20261114/viewer/comparison_20261118/downloads/as2piper_200N_vs_70N_3d_offline.html`.', '- 2행×3열: 위 이전 200N, 아래 현재 70N. 열은 20k / 30k / 45k. 모델별 학습 당시 형상 사용. 회전/확대/이동/단일 보기/시간 이동/재생/카메라 연결 지원.', '', '## 조건','', '- 이전 시연은 72초가 아닌 정지 64초, 이동 36초. EE 위치·방향 경유점 및 이동 속도 segment가 원본 metadata와 일치함을 trajectory_identity.json으로 검사.', '- 정지: 지면에 고정된 world xyz/rpy 궤적, 선속도·각속도 명령 0.', '- 이동: EE xy는 실제 몸통 위치와 yaw를 따라가고 z는 지면 기준. 기존과 같은 vx/yaw 변화, vy 명령 정확히 0. 따라서 정책별 실제 이동이 다르면 EE world xy도 달라지며, 같은 world 경로를 강제한 실험은 아님.', '- 평지·seed1·DR/push OFF·8 replica/모델. 90초 timeout, 초기 perturbation 제거, PhysX 첫 reset 뒤 미세 상태 차이는 기존처럼 보존. 배포 history actor, optimizer update 0.', '- 현재 10k/20k/30k/45k의 원시 rollout은 함께 보존했으며 표시 비교는 이전/현재 각각 20k·30k·45k를 사용. 실패 구간 및 reset을 제거하지 않음.', '- PhysX에서 policy rollout 계산. MuJoCo는 실제 URDF 형상과 기록 관절각의 FK 추출만 수행; 브라우저에서는 저장된 결과를 재생.', '', '## 결과: 8 replica, 첫 2초 제외','', '|시나리오|모델|EE 평균(cm)|P95(cm)|방향 평균(°)|실패 reset|','|---|---|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['scenario']}|{r['model']}|{r['position_mean_cm']:.2f}|{r['position_p95_cm']:.2f}|{r['orientation_mean_deg']:.2f}|{r['failures']}|")
lines+=['','- 방향 오차는 이번 prescribed orientation에 대한 진단값. 기존 orientation observation/loss 구조를 변경하지 않았으며 별도 orientation 추종 정책을 학습한 것이 아님.', '- TCP 바닥 접근과 손가락 contact는 물체 grasp 성공을 의미하지 않음. 물체·gripper 닫힘 명령은 없음.', '- 이 동적 궤적 평가와 앞선 중앙 EE 소규모 궤적 평가는 다른 시험. 결과를 혼합해 해석하지 않음.', '', '## 파일','', '- current_ground64/, current_motion36/: PhysX states·metadata·초기 상태.', '- export_ground64/, export_motion36/: 모델별 mesh·body pose·signal export.', '- comparison.json/csv, build.json, browser_checks.json, trajectory_identity.json 및 미리보기 PNG.', '- capture.sh → export_current.py → build_viewer.py → build_offline.py → check_browser.py → report.py 순서. 기존 원본/정책/학습 설정 수정 없음.']
OUT.joinpath('REPORT_KO.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(rows,ensure_ascii=False,indent=2))
