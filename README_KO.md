# AS2 + reBot low-level 복구용 백업

서버가 멈춰도 작업을 이어 갈 수 있도록, 바뀐 파일을 약 1시간마다 올리는 브랜치다.
학습용 코드의 기준 브랜치는 `feat/as2rebot-heightfield`이고, 여기 코드는 작업 폴더의 사본이다.

## 들어 있는 것

| 폴더 | 내용 |
|---|---|
| `low-level-as2rebot/` | 학습 코드, 로봇 모델, 시험 |
| `docs/rebot_low_level_design/` | 설계 문서, 실험 계획과 판정 기준(`research/lean_experiment_plan.md`), 그림과 영상, EE 목표 범위 3D 화면(`visuals/ee_goal_range/index.html`) |
| `scratch-tools/` | 측정, 영상, W&B 조회 도구. 경로가 원래 서버 기준이라 옮긴 뒤 고쳐야 한다 |

**들어 있지 않은 것:** 정책 저장본은 W&B `quadruped_capstone/as2rebot-low`의 `policy_files` run에 있다(optimizer 포함).
하드웨어 CAD(`docs/as2_back_profiles`, `docs/ref`), 분석 원자료(npz), Isaac Gym, 인증 정보는 백업하지 않는다.

## 되살리는 방법

```bash
git clone --single-branch --branch backup/as2rebot https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git as2rebot-backup
```

1. `low-level-as2rebot/`과 `docs/`를 새 작업 폴더로 옮긴다.
2. `low-level-as2rebot/README_KO.md`대로 Isaac Gym Preview 4와 환경을 준비한다.
3. W&B `policy_files`에서 필요한 저장본(예: `V4_4000.pt`)을 받는다.
4. 평가는 `./run.sh --mode evaluate --checkpoint <파일>`로 한다.

## 선택한 설정 V4

처음부터 학습하는 명령(seed만 바꿔 반복):

```bash
./run.sh --mode train --preset V --leg-box yaw --terrain mixed --arm-limit -4 --pitch -3 --pitch-ref 10 --pitch-stiff 5 --mirror 1 --num-envs 6144 --iterations 20000 --seed 1 --name cmp_V4_seed1 --wandb online
```

| 학습 | W&B run | 코드 커밋 |
|---|---|---|
| V4 seed 1 | `ay154yz9` | `cfc5736c` |
| V4 seed 2 | `6nu87jl8` | `558e2d70` |

진행 상황과 판정은 `research/lean_experiment_plan.md`의 마지막 절을 본다.
