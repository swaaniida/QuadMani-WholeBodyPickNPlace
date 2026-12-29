# CPU 검증 스크립트

학습 코드가 아니라 **시험 전용**이다. 프로젝트 폴더는 읽기만 하고, 지정한 임시 폴더에 사본을 만든다.

```bash
bash setup_rig.sh <빈 임시 폴더>
```

그다음 `. <임시 폴더>/env.sh`를 실행한 셸에서 돌린다. 각 시험은 약 1분이다.

| 스크립트 | 내용 | 예 |
|---|---|---|
| `online.py` | 움직이는 EE 목표 추종. 인수: 최대 반경, 추가 회전, 하중, 그리퍼 각도, URDF 이름 | `python3 online.py .70 .08 0 .6 training` |
| `armhold.py` | 고정 목표 오차 | `python3 armhold.py rebot 400 40 0 1` |
| `leg.py` | 다리 gain 비교 | `python3 leg.py 80,80,88.18 2.941,2.776,2.719 stand` (또는 `air`) |
| `force.py` | 학습된 정책의 발 접촉력 기록 | `python3 force.py <checkpoint> 70N45k plane` |
| `thr.py`, `thr2.py` | 임계값별 벌점 크기와 발 들림 이득, 착지 구분력. 저장된 `foot_forces/` 사용 | `python3 thr2.py` |
| `home2.py` | 팔 초기 자세 탐색. `/tmp/as2-drawing-deps` 필요 | |
| `standrew.py` | 정지 자세의 보상 항별 값 | `python3 standrew.py zero four-foot` |
| `final.py` | 정지 시험, PPO 22회 | `python3 final.py stand` (또는 `ppo_plane`, `ppo_rough`) |
| `mount.py` | 장착 위치 비교 (MuJoCo) | 쓰기 가능한 폴더에서 실행 |
| `goals.py`, `pitch.py`, `pitch2.py` | EE 목표 도달률. `/tmp/as2-drawing-deps` 필요 | `python3 goals.py 150` |

- `online.py`의 환경변수: `SEED`, `VLIM`(목표각 속도 제한), `EFF`(토크 한계를 코드로 적용).
- 시험용 설정의 몸통 질량·CoM DR은 PiPER 값을 물려받는다. 이식할 때 reBot 값으로 바꾼다.
- 접촉력 시험은 PiPER 기준 정책으로 했다.
- CPU PhysX 스레드는 1개여야 한다. 2개 이상이면 발 접촉력이 0으로 기록된다.
