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
3. W&B `policy_files`에서 필요한 저장본(예: `V4_4000.pt`)을 받는다. V4는 1,000회마다 올라간다.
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
| `diag_V4_delay6k` (V4 seed 1의 6,000회에서 지연 학습 시험) | `4bl57f6z` | `b5f2dbb6` |
| `cmp_V4d6k_seed1` (이전 본학습, 위 시험의 6,800회에서 같은 설정으로 이어 가다 8,400회에서 멈추고 보존(예전 팔 gain, 비교용)) | `4lkl4isv` | `b5f2dbb6` |
| `cmp_V4d6k_seed2` (seed 2 반복, cmp_V4_seed2의 2,600회에서 8,000회까지) | `fi7y1y53` | `b5f2dbb6` |
| `cmp_HW1_seed1` (팔 gain 범위를 고치려고 초반에 중단) | `ii3s51mb` | `65d6a05b` |
| `cmp_HW2_seed1` (4,000회 판정 실패로 멈추고 보존(55절). 실물 값을 넣어 처음부터 20,000회. 옵션은 lean_experiment_plan.md 40~41절) | `u7u5qmcs` | `e3f47021` |
| `diag_HW2k_critic` (HW2의 1,600회에서 갈라 `--critic-state 1`만 바꾼 시험, 2,430회까지. 45~46절) | `3k7r2m78` | `e3f47021` |
| `diag_HW2k_nofric` (HW2의 1,600회에서 갈라 `--leg-friction 0`만 바꾼 시험. GPU 자리 때문에 약 1,650회에서 멈춤, 판정 없음) | `raif97rf` | `e3f47021` |
| `cmp_HW2c_seed1` (**구조 확인 학습, 62, 68절. 12,000회 판정 통과(94, 96절, VBC 항목 16/16). GPU 메모리 때문에 13,200회에서 멈춤(97절).** 위 critic 시험의 2,431회에서 같은 설정으로 20,000회까지 이어 감. 53절) | `rlmgh3ze` | `e3f47021` |
| `diag_HW2k_delay` (HW2의 2,600회에서 갈라 `--delay-from 2600`만 바꾼 시험, 3,630회까지. 54~55절) | `v874xo18` | `e3f47021` |
| `diag_HW2c_delay` (**4,630회에 종료, 채택하지 않음, 75절**) (HW2c의 3,600회에서 갈라 `--delay-from 3600`만 바꾼 시험, 4,630회까지. 62절) | `pisf8w9t` | `e3f47021` |
| `final_seed1` (**최종 본학습**, 구조 확인 학습의 설정으로 0회부터 최대 45,000회, 지연 6,000회부터. 명령은 research/final_design.md. 1/1 06:59:56 시작, 84절. 6,800, 8,000, 10,000, 12,000회 판정 통과, 15,000회 판정 통과. 11,800회부터 평가한 네 저장본이 VBC 항목 16/16: 101, 108, 111, 116, 119절. 15,000회에 같은 학습을 --resume으로 다시 켬: 115절) | `xsfwg18q` | `e3f47021` |
| `diag_HW2c_yawW2` (원인 시험: HW2c의 12,600회에서 갈라 `--yaw-weight 2`만 바꿈, 600회. 13,200회에 종료, **채택**: 104, 109절) | `t7n0z4w7` | `c2fe167e` |
| `final2_seed1` (본학습 2: 본학습과 같고 `--yaw-weight 2`만 다름. 0회부터. 1/1 21:04 시작, 3,600회까지 자세 통과, 밀기에 약하고 공중 손끝 기준을 3,600회에 0.6 mm 넘김: 109, 113, 114, 117절. 6,800회 40절 2번 통과, VBC 항목 16/16: 120절. 7,600~8,000회 평균 바닥 yaw RMSE 0.065(final 0.128)로 회전 보상 2.0의 효과 확인: 122절. 10,000, 12,000, 15,000회 통과, 16/16: 125, 127, 128절) | `invqox2y` | `c2fe167e` |
| `diag_V4_far14` (V4 seed 1의 2,600회에서 거리별 숙임 시험) | `bo5bjlba` | `558e2d70` |

**멈춘 학습을 이어 가려면** (`policy_files`의 저장본과 manifest를 쓴다. seed 2의 이름은 `V4s2_...`이다)

1. `feat/as2rebot-heightfield`에서 표의 커밋을 받는다. 코드가 다르면 이어 가기가 거부된다.
2. `runs/cmp_V4_seed1/`을 만들고 `V4_manifest.json`은 `manifest.json`으로, `V4_4000.pt`는 `model_4000.pt`로 이름을 바꿔 넣는다.
3. 원래 학습이 멈춘 것을 확인한 뒤 실행한다. 같은 W&B run에 이어서 기록된다.

```bash
./run.sh --mode train --resume runs/cmp_V4_seed1 --wandb online
```

진행 상황과 판정은 `research/lean_experiment_plan.md`의 마지막 절을 본다.
