# Flat 좌우 강도 증가 외력 평가

## 시험 설정

- 두 체크포인트를 각자 정책으로 평가했다. 평가 terrain은 plane, μ=0.6, 명령은 전진 0.3 m/s, 시작부터 2 s 안정화 후 ramp. 반복별 초기 yaw와 다리 joint offsets는 이전 평가와 같은 고정 범위를 썼다.
- 몸통 `robot/base_link`에 world-Y축 방향으로 좌우 교대 외력을 적용했다. 좌우 방향마다 강도를 올리는 4쌍: ±50, ±70, ±90, ±110 N. 각 힘은 0.18 s 지속했고 펄스 사이 간격은 seed 20261110에서 0.95~1.30 s로 생성했다.
- 이벤트별 impulse는 9.0, 12.6, 16.2, 19.8 N·s 순서다. 같은 물리적 힘을 두 로봇에 적용했으므로 질량 차이로 가속도 응답은 다를 수 있다.
- root 몸통의 world-Y 속도 변화를 펄스 직전/직후에 계산했다. 각 힘의 방향에 맞춰 Δvy 부호가 왕복하고, 힘 크기와 함께 변화량도 커졌다. 이는 힘 텍스트만 렌더링한 것이 아니라 동역학에 실제 반영됐음을 확인하는 수치다.
- 영상은 두 로봇을 나란히 보여주며 카메라 azimuth 135°를 18초 내내 고정했다. 표시된 힘 방향·크기는 simulator의 실제 `xfrc_applied` 기록과 대조했다.

## 결과

| 결과 | PiPER + Orin64 | AS2 단독 |
|---|---:|---:|
| 생존 | 8/8 | 8/8 |
| 힘 실제 적용 | 64/64 | 64/64 |
| XY 속도 RMSE 평균 (m/s) | 0.168 | 0.204 |
| 회차별 최대 기울기 평균 (°) | 7.59 | 9.49 |
| 관측 최대 기울기 (°) | 7.66 | 10.08 |
| 접촉 발 미끄럼 평균 (m/s) | 0.037 | 0.041 |

외란 pulse 동안의 평균 최고 XY 속도오차는 힘이 50 N에서 110 N으로 커질수록 커졌다.

| 힘 크기 | PiPER + Orin64 평균 peak XY 오차 | AS2 평균 peak XY 오차 |
|---:|---:|---:|
| 50 N | 0.285 m/s | 0.372 m/s |
| 70 N | 0.402 m/s | 0.519 m/s |
| 90 N | 0.482 m/s | 0.577 m/s |
| 110 N | 0.605 m/s | 0.790 m/s |

| 좌우 힘 | PiPER + Orin64 Δvy | AS2 Δvy |
|---|---:|---:|
| +50 N (+Y) | +0.233 m/s | +0.325 m/s |
| −50 N (−Y) | −0.250 m/s | −0.263 m/s |
| +70 N (+Y) | +0.277 m/s | +0.337 m/s |
| −70 N (−Y) | −0.329 m/s | −0.302 m/s |
| +90 N (+Y) | +0.396 m/s | +0.376 m/s |
| −90 N (−Y) | −0.369 m/s | −0.493 m/s |
| +110 N (+Y) | +0.473 m/s | +0.553 m/s |
| −110 N (−Y) | −0.479 m/s | −0.566 m/s |

Δvy는 각 pulse 직전과 직후의 world lateral velocity 평균 차이를 8회 반복에 걸쳐 평균한 값이다. Gait와 policy response도 포함된다.

## 영상과 원자료

- 고정 시점 좌우 비교: `flat_lateral_force_ladder_fixed_view.mp4`
- 영상 metadata 및 trial 0 실제 event 수: `flat_lateral_force_ladder_fixed_view.json`
- 실제 힘 schedule: 각 `loaded/force_events.json`, `as2/force_events.json`
- 반복별 event 반응: 각 `loaded/force_event_response.csv`, `as2/force_event_response.csv`
- 전체 시험 조건/trajectory/요약/로그는 `loaded/`와 `as2/`에 저장했다.
- event time sequence, profile seed, checkpoint hashes는 각 run의 `config.json`과 `force_events.json`에서 확인할 수 있다.
