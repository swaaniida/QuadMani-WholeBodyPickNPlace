# 회전 중 좌우 외력 평가 및 방향 화살표 가시성 개선

## 시험 조건

- 두 로봇에 flat plane, 마찰계수 0.6, 전진 명령 0.3 m/s와 yaw-rate 명령 0.6 rad/s를 적용했다.
- `robot/base_link`에 world-Y 방향 외력 8회를 좌우 교대로 적용했다. 힘 크기는 70, 90, 110, 130 N, pulse 길이는 0.18초이며 이전 강도 시험과 같은 seed 및 시간표를 썼다.
- 카메라 azimuth는 135°로 고정했다. +Y는 화면 오른쪽, −Y는 화면 왼쪽이다. 작은 반투명 화살표로 힘 방향을 표시했다.

## 결과

| 항목 | PiPER + UMI + Orin64 | AS2 단독 |
|---|---:|---:|
| 생존 | 8/8 | 8/8 |
| 외력 실제 적용 | 64/64 | 64/64 |
| 평균 yaw-rate 오차 (rad/s) | 0.103 | 0.113 |
| 전체 시험 구간 평균 실제 yaw-rate (rad/s) | 0.509 | 0.522 |
| 반복별 최대 기울기 평균 (°) | 8.09 | 6.85 |

힘 pulse 동안 평균 최고 XY 속도 오차 및 평균 최고 기울기:

| 힘 | PiPER + Orin64 오차 (m/s) | 기울기 (°) | AS2 오차 (m/s) | 기울기 (°) |
|---:|---:|---:|---:|---:|
| 70 N | 0.444 | 1.77 | 0.569 | 3.13 |
| 90 N | 0.524 | 1.93 | 0.699 | 2.52 |
| 110 N | 0.586 | 1.90 | 0.782 | 3.41 |
| 130 N | 0.730 | 2.71 | 1.015 | 4.71 |

실제 yaw-rate가 두 모델 모두 약 0.5 rad/s였으며, 회전 중에도 8개 외력이 모두 적용됐다. 화살표는 body 방향이 아니라 **world-Y 외력 방향**을 표시한다. 따라서 로봇이 yaw 회전해도 외력 벡터와 같은 화면 방향을 유지하는 것이 맞다.

## 산출물

- `flat_turning_force_arrows_fixed_view.mp4`: yaw 회전 중 좌우 외력, 작은 반투명 화살표가 포함된 비교 영상
- `flat_turning_force_arrows_fixed_view.json`: 프레임·카메라·실제 pulse 개수
- `loaded/`, `as2/`: trajectory, force event 적용 기록, checkpoint hash 및 config
- `loaded.log`, `as2.log`, `render.log`: 실행 로그

평가 명령은 `unitree_rl_mjlab` 루트에서 각 로봇의 checkpoint를 지정해 실행한다.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/evaluate_headpiper.py \
  --robot loaded --terrain flat --suite nominal --force-ladder \
  --force-ladder-max 130 --force-ladder-yaw 0.6 --repeats 8 --seconds 18 \
  --device cuda:0 --checkpoint <loaded_checkpoint> \
  --output reports/stability_flat_force_arrow_turning_20261110/loaded
```
