# 이전 trajectory 그대로: 200N / 70N 3D 정책 비교

## 열기

- 이동 36초: http://localhost:8774/comparison_20261118/?scenario=motion36_vy0
- 정지 64초: http://localhost:8774/comparison_20261118/?scenario=ground64
- 서버 없이 열기: `reports/ee_ground_compare_20261114/viewer/comparison_20261118/downloads/as2piper_200N_vs_70N_3d_offline.html`.
- 2행×3열: 위 이전 200N, 아래 현재 70N. 열은 20k / 30k / 45k. 모델별 학습 당시 형상 사용. 회전/확대/이동/단일 보기/시간 이동/재생/카메라 연결 지원.

## 조건

- 이전 시연은 72초가 아닌 정지 64초, 이동 36초. EE 위치·방향 경유점 및 이동 속도 segment가 원본 metadata와 일치함을 trajectory_identity.json으로 검사.
- 정지: 지면에 고정된 world xyz/rpy 궤적, 선속도·각속도 명령 0.
- 이동: EE xy는 실제 몸통 위치와 yaw를 따라가고 z는 지면 기준. 기존과 같은 vx/yaw 변화, vy 명령 정확히 0. 따라서 정책별 실제 이동이 다르면 EE world xy도 달라지며, 같은 world 경로를 강제한 실험은 아님.
- 평지·seed1·DR/push OFF·8 replica/모델. 90초 timeout, 초기 perturbation 제거, PhysX 첫 reset 뒤 미세 상태 차이는 기존처럼 보존. 배포 history actor, optimizer update 0.
- 현재 10k/20k/30k/45k의 원시 rollout은 함께 보존했으며 표시 비교는 이전/현재 각각 20k·30k·45k를 사용. 실패 구간 및 reset을 제거하지 않음.
- PhysX에서 policy rollout 계산. MuJoCo는 실제 URDF 형상과 기록 관절각의 FK 추출만 수행; 브라우저에서는 저장된 결과를 재생.

## 결과: 8 replica, 첫 2초 제외

|시나리오|모델|EE 평균(cm)|P95(cm)|방향 평균(°)|실패 reset|
|---|---|---:|---:|---:|---:|
|ground64|이전 200N 20k|1.90|3.52|6.09|0|
|ground64|이전 200N 30k|2.29|5.78|7.50|0|
|ground64|이전 200N 45k|1.93|4.11|6.35|0|
|ground64|현재 70N 20k|2.72|5.98|10.35|0|
|ground64|현재 70N 30k|2.67|5.95|10.31|0|
|ground64|현재 70N 45k|2.53|6.21|8.06|0|
|motion36_vy0|이전 200N 20k|3.26|8.24|5.14|0|
|motion36_vy0|이전 200N 30k|3.55|10.55|5.49|0|
|motion36_vy0|이전 200N 45k|2.39|5.26|5.54|0|
|motion36_vy0|현재 70N 20k|2.29|5.24|6.32|0|
|motion36_vy0|현재 70N 30k|2.34|5.26|6.12|0|
|motion36_vy0|현재 70N 45k|2.28|5.44|5.84|0|

- 방향 오차는 이번 prescribed orientation에 대한 진단값. 기존 orientation observation/loss 구조를 변경하지 않았으며 별도 orientation 추종 정책을 학습한 것이 아님.
- TCP 바닥 접근과 손가락 contact는 물체 grasp 성공을 의미하지 않음. 물체·gripper 닫힘 명령은 없음.
- 이 동적 궤적 평가와 앞선 중앙 EE 소규모 궤적 평가는 다른 시험. 결과를 혼합해 해석하지 않음.

## 파일

- current_ground64/, current_motion36/: PhysX states·metadata·초기 상태.
- export_ground64/, export_motion36/: 모델별 mesh·body pose·signal export.
- comparison.json/csv, build.json, browser_checks.json, trajectory_identity.json 및 미리보기 PNG.
- capture.sh → export_current.py → build_viewer.py → build_offline.py → check_browser.py → report.py 순서. 기존 원본/정책/학습 설정 수정 없음.

## 2행×3열 뷰어 검증

- 위: 이전 200N, 아래: 현재 70N. 열: 20k / 30k / 45k. 두 시나리오에서 DOM 화면 좌표로 2행×3열 배치 검증.
- 6개 checkpoint 선택·시점 회전·확대·재생/정지 검증 통과. 독립 HTML은 서버 없이 네트워크 OFF로 로딩·렌더링 확인. 브라우저 오류 및 외부 네트워크 요청 0.
- 동일 HTML 파일 경로에 갱신. 기존에 내려받은 파일은 다시 다운로드해야 함.
