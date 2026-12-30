# AS2 + reBot B601-DM low-level 학습

VBC 구조(다리 RL + 팔 IK)를 AS2 + reBot + Thor low-frame에 옮긴 코드다. 설계 근거는 [DESIGN_KO.md](../docs/rebot_low_level_design/DESIGN_KO.md)에 있다.

**현재 상태:** CPU에서 짧은 학습, 이어하기, 평가를 확인했다. GPU 실행은 아직 하지 않았다.

## 3090 PC에서 시작하기

### 1. 조건

- **Ubuntu 20.04 또는 18.04** (Isaac Gym 공식 지원). Windows에서는 실행되지 않는다. WSL2는 NVIDIA가 지원하지 않으므로 듀얼 부팅을 권한다.
- NVIDIA 드라이버 470 이상, Miniconda, `build-essential`.
- 빈 디스크 약 15 GB.

### 2. 파일 받기

저장소 전체는 수 GB이므로 이 폴더와 설계 문서만 받는다. 이 폴더에는 Git LFS가 필요 없다. Git 2.25 이상이 필요하다.

```bash
git clone --no-checkout --filter=blob:none https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git
```

```bash
cd QuadMani-WholeBodyPickNPlace && git sparse-checkout init --cone && git sparse-checkout set low-level/vbc-as2piper/workspace-current/low-level-as2rebot low-level/vbc-as2piper/workspace-current/docs/rebot_low_level_design && git checkout feat/as2rebot-low-level
```

```bash
cd low-level/vbc-as2piper/workspace-current/low-level-as2rebot
```

Isaac Gym Preview 4는 라이선스 때문에 저장소에 없다. 서버의 `third_party/isaacgym` 폴더(843 MB)를 복사하거나 NVIDIA에서 직접 받는다.

### 3. 환경 만들기

`/path/to/isaacgym/python`은 실제 경로로 바꾼다.

```bash
./setup_3090.sh /path/to/isaacgym/python
```

### 4. GPU 시험 (수 분)

평지와 거친 지형에서 모든 로봇의 발 접촉을 검사한 뒤 50회 학습한다. 6,144개 환경으로 먼저 하고, 실패하면 4,096개로 줄인다. GPU 메모리와 예상 학습 시간이 나온다.

- `Physics Device: cuda` 가 없다는 메시지: 물리가 GPU에서 돌지 않는다. 드라이버부터 확인한다.
- `foot contact is missing on rough ground`: 평지 비교 학습은 해도 된다. **R 단계는 `--preset R --terrain flat`으로 평지에서만 한다.** 이전 PiPER 학습의 로그가 이 상태로 보인다.

```bash
conda activate as2rebot && ./gpu_check.sh
```

### 5. 비교 학습 시작

W&B에 올리려면 먼저 `wandb login`을 한다. 인터넷 없이 기록만 남기려면 `online`을 `offline`으로 바꾼다.

```bash
conda activate as2rebot && ./train_compare.sh online
```

- W → C → B0 → C(seed 2) → B0(seed 2) → A2 → A4 → A1 → A3 순서로 5,000회씩 돌린다. 총 9개다.
- 마지막에 0 kg과 1 kg, 행동 지연 0과 1 step의 평가표 4개를 만든다. 지연은 모든 정책에 똑같이 적용한다.
- 일부만 돌리려면 `JOBS="W:1 C:1" ./train_compare.sh online`처럼 쓴다.
- W는 PiPER 70 N 45,000회 정책에서 이어 학습하므로 회차가 45,000부터 표시된다.
- 처음부터 학습하는 실험은 VBC 규칙대로 첫 5,000회에 전진 명령만 준다. **이 실험들의 후진 결과는 비교에 쓰지 않는다.**
- 중간에 꺼지면 같은 명령을 다시 실행한다. 끝난 학습은 건너뛰고, 중단된 학습은 마지막 저장점(200회 간격)부터 잇는다.
- 터미널을 닫아도 계속 돌리려면 `tmux` 안에서 실행한다.
- W는 `runs/cmp_W_seed1/model_50000.pt`에 저장된다.
- 결과는 `runs/compare_<무게>_delay<지연>.txt`에 있다.

### 6. 본 학습 (R)

비교에서 고른 정책에서 이어 20,000회 학습한다. R은 C 설정을 기본으로 쓴다. B0가 더 나았다면 `--velocity max --crouch 0`을 붙인다.

```bash
./run.sh --mode train --preset R --init-checkpoint runs/cmp_C_seed1/model_5000.pt --num-envs $(cat num_envs.local) --name stage_R --wandb online
```

중단된 뒤에는 이렇게 잇는다.

```bash
./run.sh --mode train --resume runs/stage_R --wandb online
```

### 학습 중 볼 값 (W&B 또는 `runs/<이름>/metrics.jsonl`)

| 값 | 정상 |
|---|---|
| `Force/support_ratio` | 1.0–1.1. 0.8 아래면 접촉 기록이 빠진 것이니 멈춘다 |
| `Train/mean_episode_length` | 처음 30–100회에 18 근처까지 줄었다가 100–200회부터 늘어 500에 가까워진다 |
| `Reset/failures_per_1000_env_steps` | 이전 GPU 학습은 400–600회에 0.05–0.07. 계속 1을 넘으면 문제다 |

시뮬레이션 상태가 깨진 로봇(NaN, 불가능한 속도)은 그 step에 리셋하고 학습에서 뺀다. `Guard/invalid_share`는 0에 가까워야 하고, 0.1%를 10회 연속 넘거나 한 번에 5%를 넘으면 학습이 멈춘다. 자세한 기록은 run 폴더의 `guard.jsonl`에 있다.

평가표의 `pitch`도 본다. CPU 소규모 학습은 800회 무렵 바닥 목표에서 18–41° 숙였다. 5,000회 정책이 바닥 목표에서 여전히 30° 넘게 숙이면 R로 넘어가지 말고 원인을 먼저 본다.

## 실험 설정

| 이름 | B0와 다른 점 |
|---|---|
| B0 | 기준. 평지, 접촉력 임계값 150 N |
| A1 | 접촉력 임계값 40 N (VBC 값) |
| A2 | 명령보다 빠를 때도 느릴 때와 같은 만큼 감점 |
| A3 | 정지 중 발 들림 −0.5 |
| A4 | 바닥 목표일 때만 몸을 숙이거나 낮추는 벌점을 줄임 |
| **C** | A2 + A4. CPU 소규모 비교에서 고른 주 후보 |
| W | C와 같은 설정, PiPER 70 N 정책에서 시작 |
| R | C + 바닥 목표 추가 추출 30%, 평지 40% + 거친 지형(±6 cm), 20,000회 |

각 이름이 실제로 한 가지만 바꾸는지는 `--mode check`가 검사한다. 개별 값은 `--force`, `--velocity`, `--stand-feet`, `--crouch`, `--floor`, `--terrain`, `--payload`, `--orientation`으로 바꿀 수 있다.

A2는 `--velocity sym`, A3는 `--stand-feet -0.5`, A4는 `--crouch 1`과 같다.

## 평가

```bash
./run.sh --mode evaluate --checkpoint runs/stage_R --eval-terrain mixed --eval-payload 1
```

팔 모드(`arm_ik`)는 학습 때의 값을 자동으로 쓴다. 체크포인트에 저장된 설정, 같은 폴더의 `manifest.json` 순서로 읽고, 둘 다 없으면 경고를 내고 `vbc`로 평가한다. `--arm-ik`를 주면 그 값이 우선이고 파일 이름에 붙는다. 지형과 지연은 학습과 달라도 그대로 평가하고 `EVAL NOTE`로 알린다.

학습 중 평가는 `./tools/mid_eval.sh`가 한다. 이름이 `cmp_`로 시작하지 않는 run은 `RUN_NAMES="geo_*" ./tools/mid_eval.sh`처럼 지정한다.

정지·전진·후진·회전 여섯 명령을 공중 목표와 바닥 목표로 나눠 잰다. 넘어짐, 속도, EE 오차, 몸통 높이, 발별 접촉 비율, 접촉력이 나온다.

## 폴더

- `as2rebot/`: 설정 선택, 학습, 이어하기, 평가
- `legged_gym/`, `rsl_rl_local/`: VBC 환경과 PPO. 원본은 `low-level-as2piper-head-orin-deploy`이고 수정하지 않았다
- `resources/`: 학습용 URDF와 충돌 형상. `tools/make_urdf.py`로 다시 만든다
- `hardware.json`: reBot 질량에서 계산한 gain과 DR 범위. `tools/derive_hardware.py`로 다시 만든다
- `checkpoints/`: W의 출발점으로 쓰는 PiPER 70 N 정책 사본
- `tests/`: 바닥 목표 추종, 목표 분포, 보상 옵션 시험
