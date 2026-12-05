# AS2 slope 보행 안정성 및 방향별 외력 평가

## 평가 대상과 조건

- AS2 단독과 AS2 + 머리 고정 PiPER/UMI/Orin64를 각자 학습한 `model_10000.pt` 정책으로 평가했다. 하드웨어 효과와 정책 효과를 분리하는 실험은 아니다.
- slope 지형 생성값: 20×20 m 패치, difficulty 0.2, friction μ=0.6. 초기 정지 2 s, 명령 1 s ramp, 측정은 4 s 이후. 노이즈·CoM randomization·encoder bias는 껐다.
- nominal 보행은 전진 0.3/0.8 m/s, 제자리 yaw 0.6 rad/s, stand 각 8회(모델당 32회).
- 힘 시퀀스 시험은 전진 0.3 m/s로 걷는 동안 모델당 8회 반복했다. seed 20261110으로 생성한 동일한 힘 방향·시점·크기를 양쪽에 적용했다.
- 각 시퀀스는 40 N, 0.12 s 힘 펄스 8회다. 수평 방위각 8방향(0°~315°), 고도각은 +15°/-15° 교대, 펄스 간격은 0.85~1.35 s 무작위다. 힘은 world 좌표계에서 `robot/base_link`에 적용했다. 총 충격량은 펄스당 4.8 N·s이며, 같은 힘이므로 두 로봇의 가속도 크기는 질량 차이만큼 다르다.
- CCD 반복 상한은 기본 500에서 2,000으로 높였고 contact sensor maxmatch는 500으로 유지했다. 그래도 경고가 남아 있어 아래 수치는 충돌 계산 수렴 한계를 함께 표시한 시뮬레이션 결과다. 실물 안정성 인증으로 해석하지 않는다.

## 결과 요약

| 시험 | PiPER + Orin64 | AS2 단독 |
|---|---:|---:|
| Nominal slope 반복 생존 (32회) | 32/32 | 32/32 |
| 8회 방향별 외력 시퀀스 생존 | 8/8 | 8/8 |
| 힘 펄스 실제 적용 | 64/64 | 64/64 |

| Nominal slope 지표 | PiPER + Orin64 | AS2 단독 |
|---|---:|---:|
| XY 속도 RMSE 평균 (m/s) | 0.139 | 0.113 |
| 회차별 최대 기울기 평균 (°) | 8.053 | 8.483 |
| 관측 최대 기울기 (°) | 16.316 | 17.137 |
| 접촉 발 미끄럼 평균 (m/s) | 0.057 | 0.058 |

| 외력 시퀀스 지표 | PiPER + Orin64 | AS2 단독 |
|---|---:|---:|
| XY 속도 RMSE 평균 (m/s) | 0.265 | 0.218 |
| 회차별 최대 기울기 평균 (°) | 15.361 | 16.573 |
| 접촉 발 미끄럼 평균 (m/s) | 0.077 | 0.072 |
| 발 접촉력 최고치 평균 (N) | 341.683 | 291.813 |

## CCD 경고와 해석

- 2,000회 설정 nominal slope: PiPER+Orin64 97회, AS2 단독 107회.
- 2,000회 설정 방향별 외력 slope: PiPER+Orin64 80회, AS2 단독 92회.
- 모든 nominal 시험과 힘 시퀀스가 종료까지 생존했고, 각 힘 시퀀스의 8개 방향 펄스가 8회 모두에서 실제 40 N으로 기록됐다. CCD 경고가 남았으므로 특히 힘 접촉 직후의 세부 수치는 참고값으로 보고, 결론은 “이번 시뮬레이션에서 생존하며 회복했다”로 한정한다.
- 이전 영상에서 힘이 작아 보였던 이유를 궤적으로 확인했다. 외력 버퍼에는 trial마다 8회 모두 40 N이 기록됐고, pulse 직전/직후 월드 속도 차이를 힘 방향으로 투영한 평균은 PiPER+Orin64 0.133 m/s, AS2 0.163 m/s였다. 이는 보행 제어 반응도 포함한 값이다. 따라서 외력은 작동했지만 0.12초·4.8 N·s 펄스가 짧아 영상에서는 움직임이 작게 보였다.
- 두 모델의 정책이 다르므로 수치 차이를 하드웨어 단독 원인으로 보지 않는다. 같은 force profile을 비교했지만, 각 정책의 command tracking과 자세 반응을 함께 비교한 결과다.

## 파일

- 단일 좌우 비교 영상(8회 외력, 4개 카메라 방위각): `slope_directional_forces_paired.mp4`
- 영상 메타데이터·적용된 이벤트 수: `slope_directional_forces_paired.json`
- 힘 방향·시각·충격량 대응표: 각 `loaded_force_sequence/force_events.json`, `as2_force_sequence/force_events.json`
- 회차별 event 적용·외란 직후 기울기/속도 오차: 각 `force_event_response.csv`
- 각 실험의 `config.json`, `trials.csv`, `summary.csv/json`, `trajectories.npz`, `timeseries.csv`, 로그는 해당 디렉터리에 보존했다.
- 재실행 도구: `scripts/evaluate_headpiper.py --terrain slope --ccd-iterations 2000`; 힘 시퀀스는 여기에 `--force-sequence` 추가. 영상은 `scripts/render_paired_slope_forces.py`.
