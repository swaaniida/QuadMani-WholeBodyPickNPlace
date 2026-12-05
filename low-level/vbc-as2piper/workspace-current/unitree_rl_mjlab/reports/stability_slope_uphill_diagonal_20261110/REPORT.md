# 경사 지형 외력 비교

- 지형: 중심이 낮은 역피라미드 slope, difficulty 0.25, 설정 경사도 약 0.175(약 10°). 출발 yaw 0.15 rad, 전진 명령 0.3 m/s.
- 외력: world 좌표 8방향, 70·90·110·130 N을 각 0.18초, `robot/base_link`에 적용. 화살표는 매 카메라 시점에서 실제 힘 벡터를 투영한 방향이다.
- 두 모델 모두 생존 8/8, 힘 적용 64/64. 영상 18초, 25 fps.
- 실제 첫 trial 변위: PiPER+Orin x=1.85 m, y=0.02 m; AS2 x=1.92 m, y=0.11 m. 사선 이동은 작다. 몸통 높이도 처음보다 각각 0.070/0.053 m 낮아져 지속적인 오르막 등반 성능을 입증하는 결과로 보지 않는다.
- 기존 slope 평가처럼 CCD 2000회 상한 경고가 발생했다. 접촉 직후 지표 해석에 주의가 필요하다.

영상: `slope_uphill_diagonal_forces_paired.mp4`
원자료: `loaded/`, `as2/`의 `config.json`, `force_events.json`, `force_event_response.csv`, `trajectories.npz`, `summary.json`.
