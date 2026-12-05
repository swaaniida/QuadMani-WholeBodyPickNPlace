# Flat 보행 중 좌우 외력 시각화 및 강화 평가

## 설정

- 두 정책에 동일한 flat plane, 마찰계수 0.6, 전진 명령 0.3 m/s, 18초 평가와 동일한 외력 시간표를 적용했다.
- AS2 몸통 `robot/base_link`에 world-Y 축 외력을 8회 교대로 가했다. 크기는 좌우 한 쌍씩 70, 90, 110, 130 N이며 각 pulse는 0.18초다. 난수 seed `20261110`으로 첫 시점 3.2초와 이후 간격 0.95~1.30초를 생성했다.
- impulse는 단계별 12.6, 16.2, 19.8, 23.4 N·s다. 앞선 최대 110 N 대비 최대 힘을 18% 높였다.
- 렌더 카메라는 azimuth 135°로 고정했다. +Y는 화면 오른쪽, −Y는 화면 왼쪽을 가리키는 연한 반투명 화살표를 각 로봇 위쪽 빈 공간에 표시했다.

## 확인 결과

| 측정값 | PiPER + UMI + Orin64 | AS2 단독 |
|---|---:|---:|
| 전체 생존 | 8/8 | 8/8 |
| 실제 힘 적용 | 64/64 | 64/64 |
| 전체 XY 속도 RMSE (m/s) | 0.201 | 0.280 |
| 반복별 최대 기울기 평균 (°) | 7.95 | 15.06 |

각 힘 크기에서 pulse 중 평균 최고 XY 속도 오차와 평균 최고 기울기:

| 힘 | PiPER + Orin64 오차 (m/s) | PiPER + Orin64 기울기 (°) | AS2 오차 (m/s) | AS2 기울기 (°) |
|---:|---:|---:|---:|---:|
| 70 N | 0.395 | 2.12 | 0.507 | 3.01 |
| 90 N | 0.518 | 2.49 | 0.618 | 4.18 |
| 110 N | 0.597 | 2.15 | 0.782 | 5.22 |
| 130 N | 0.720 | 1.98 | 0.975 | 5.95 |

모든 반복에서 8개 pulse가 실제로 기록되었고, 고정 카메라 영상은 18초 전체(25 fps, 1280×424)다. 힘 방향 화살표가 +Y/−Y에서 반대로 표시되는 것을 실제 force vector와 대조했다. PiPER+Orin 모델은 이 조건에서 AS2 단독보다 속도 오차와 기울기가 낮았다. 이는 이 평가 설정에 한정된 비교이며, 현실 하드웨어 안정성 인증은 아니다.

## 산출물

- `flat_lateral_force_ladder_arrows_fixed_view.mp4`: 고정 시점 좌우 동기 비교 영상
- `flat_lateral_force_ladder_arrows_fixed_view.json`: 영상 길이, 카메라, 요청/적용 이벤트 수
- `loaded/`, `as2/`: 원 궤적, 시험별 요약, 각 pulse 적용 검증, 체크포인트 해시와 설정
- `loaded.log`, `as2.log`, `render.log`: 실행 로그

재현 명령은 저장소 루트(`unitree_rl_mjlab`)에서 실행:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_headpiper.py \
  --robot loaded --terrain flat --suite nominal --force-ladder \
  --force-ladder-max 130 --repeats 8 --seconds 18 --device cuda:0 \
  --checkpoint <loaded_checkpoint> --output reports/stability_flat_force_arrow_20261110/loaded

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_headpiper.py \
  --robot as2 --terrain flat --suite nominal --force-ladder \
  --force-ladder-max 130 --repeats 8 --seconds 18 --device cuda:0 \
  --checkpoint <as2_checkpoint> --output reports/stability_flat_force_arrow_20261110/as2

MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 \
  .venv/bin/python scripts/render_paired_slope_forces.py \
  --loaded reports/stability_flat_force_arrow_20261110/loaded \
  --as2 reports/stability_flat_force_arrow_20261110/as2 \
  --output reports/stability_flat_force_arrow_20261110/flat_lateral_force_ladder_arrows_fixed_view.mp4 \
  --fixed-camera --camera-azimuth 135
```

2026-11-10 최종 렌더: 작은 반투명 화살표를 유지하고 world-Y 힘의 화면 방향을 바로잡았다.
