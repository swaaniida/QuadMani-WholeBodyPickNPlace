# CPU 소규모 비교 (2026-12-30)

환경 256개, W&B 없음. GPU 학습 하나(5,000회 × 6,144개)의 약 0.3~1% 데이터라 경향만 본다.

- `w_<설정>_s<seed>`: PiPER 70 N 45,000회 정책에서 reBot으로 400회 이어 학습. `w_R0`, `w_RC`는 수정된 거친 지형.
- `s_<설정>_s<seed>`, `pilot_B0_s*`: 처음부터 800회 이상 학습. `table_scratch.py`로 표를 만든다(후진 제외).
- `invalid_terrain_bug_*`: 지형 충돌이 빠진 상태의 결과. **비교에 쓰지 않는다.**
- `table.py <eval json...>`: 요약표. `terrain_fall_test.py`, `floor_reward_vs_pitch.py`: 지형 추락 시험, 숙임에 따른 EE 보상.

학습별 원시 기록 `metrics.jsonl`(약 96 MB)은 GitHub 저장소에 올리지 않았다. 서버의 원본 폴더에만 있다.
