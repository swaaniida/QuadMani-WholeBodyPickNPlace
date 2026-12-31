# 3090 서버에서 코딩 에이전트에게 줄 프롬프트

아래 코드 블록 전체를 붙여 넣는다.

```text
AS2 + reBot low-level 정책 학습을 이 서버(RTX 3090 24GB)에서 시작해줘. 한국어로 보고해.

1. 조건 확인: OS(Ubuntu 20.04/18.04 필요, Windows/WSL2는 불가), NVIDIA 드라이버(470 이상), nvidia-smi의 GPU 사용 중인 프로세스, git(2.25 이상), conda, g++, tmux, 빈 디스크 15GB. 빠진 것은 알려주고, sudo가 필요한 설치는 먼저 물어봐.

2. 코드 받기 (저장소 전체는 수 GB이므로 필요한 폴더만):
   git clone --no-checkout --filter=blob:none https://github.com/swaaniida/QuadMani-WholeBodyPickNPlace.git
   cd QuadMani-WholeBodyPickNPlace && git sparse-checkout init --cone && git sparse-checkout set low-level/vbc-as2piper/workspace-current/low-level-as2rebot low-level/vbc-as2piper/workspace-current/docs/rebot_low_level_design && git checkout feat/as2rebot-low-level
   이미 clone이 있으면 git pull. 작업 폴더는 low-level/vbc-as2piper/workspace-current/low-level-as2rebot.
   그 폴더의 README_KO.md를 끝까지 읽고, 설계 근거는 ../docs/rebot_low_level_design/DESIGN_KO.md를 봐.

3. Isaac Gym Preview 4: 저장소에 없다. 이 서버에서 isaacgym/python 폴더를 먼저 찾아봐. 없으면 나에게 알려줘 (AstraGo의 third_party/isaacgym 843MB를 복사하거나 NVIDIA에서 받아야 해). 네가 임의로 다른 곳에서 내려받지 마.

4. ./setup_3090.sh <isaacgym/python 경로>
   conda 환경 as2rebot만 만들고 바꾼다. 다른 환경이나 시스템 파이썬은 건드리지 마.

5. conda activate as2rebot && ./gpu_check.sh
   - "physics is not running on the GPU": 드라이버/GPU를 확인하고 멈춰서 보고.
   - "Foot contact is missing on flat ground": 학습하지 말고 보고.
   - "foot contact is missing on rough ground": 비교 학습은 진행해도 되고, R 단계는 반드시 --terrain flat.
   - 선택된 환경 수, GPU 메모리, 예상 학습 시간을 보고해.

6. 5번이 통과하면 비교 학습을 tmux 세션에서 시작해: ./train_compare.sh online
   W&B 로그인이 안 되어 있으면 나에게 `wandb login`을 직접 하라고 해. 토큰을 네가 읽거나 출력하지 마.
   시작 후 첫 학습이 200 iteration을 넘을 때까지 확인해:
   Force/support_ratio 1.0~1.1 (0.8 아래면 멈추고 보고), Train/mean_episode_length는 30~100 iteration에서 18 근처로 줄었다가 다시 늘어야 함, Reset/failures_per_1000_env_steps.
   그 뒤에는 계속 지켜보지 말고, tmux 세션 이름, 로그 위치, 다시 확인하는 명령을 알려주고 끝내. 중단되면 같은 명령으로 이어진다.

7. 비교 9개가 끝난 뒤 다시 부르면: runs/compare_*.txt를 표로 정리하고, 0.4/0.8 m/s 속도, 바닥/공중 EE 오차, 넘어짐, 바닥 목표의 pitch를 비교해. 처음부터 학습한 정책(W 제외)의 후진 결과는 비교에 쓰지 마. 바닥 목표 pitch가 30도를 넘으면 원인부터 분석해. R 단계(20,000 iteration)는 결과를 보고하고 내 확인을 받은 뒤 시작해.

규칙: 보상, 설정 이름(B0, A1~A4, C, R), 학습 길이는 내 확인 없이 바꾸지 마. 오류를 고치려고 코드를 수정했다면 무엇을 왜 바꿨는지 보고해. 다른 사용자/다른 작업의 GPU 프로세스는 중지하지 마. runs/를 지우지 마. push는 내가 시킬 때만 해.
```
