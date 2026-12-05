# AGENTS.md — Deep-WBC AS2 + PiPER 학습 지침

## 목표와 작업 위치

- 새 Deep Whole-Body Control 통합 정책의 코드, 설정, 실험, 체크포인트는 이 디렉터리에서 관리한다.
- 목표는 원 논문의 Unified Policy를 AS2 + PiPER + UMI 그리퍼 구조에 맞게 구현하고, 보행과 EE 추종을 함께 학습·평가하는 것이다.
- 공식 참고 구현: https://github.com/MarkFzp/Deep-Whole-Body-Control
- 원 논문/프로젝트: https://manipulation-locomotion.github.io/
- 현재 이 디렉터리에는 학습 소스가 없고 `AGENTS.md`와 로봇 자산 링크만 있다. 새 세션은 먼저 디렉터리와 upstream 코드를 조사하고, upstream 원본과 AS2 포팅 코드를 구분해 보존한다. 이 디렉터리는 아직 Git 저장소가 아닐 수 있으므로 먼저 확인한다.

## 보호 대상

- 기존 AS2+PiPER 프로젝트 `/data/team/users/suhwan/vbc-as2piper`는 기준 코드·자산 참고용이다. 이곳의 학습 코드, 설정, 체크포인트, 실행 중인 작업을 변경하지 않는다. 필요한 코드는 이 디렉터리 안에 별도 복제·수정한다.
- `/data/team/users/suhwan/vbc-legacy`는 B1+Z1 baseline이다. 읽기 전용이며 수정·삭제·초기화·재설치·프로세스 종료를 금지한다.
- 공유 GPU 학습, 다른 사용자 프로세스, W&B 실행을 임의로 중지하지 않는다. `pkill`, `killall`, `git reset --hard`, `git clean -fdx`, 대량 삭제를 사용하지 않는다.
- 인증 파일, 토큰, 비밀번호, SSH 키, `auth.json`, 개인 Codex 홈 `/data/team/users/suhwan/codex-home`을 읽거나 출력하지 않는다.
- 장시간 학습이나 W&B online 실행은 사용자가 요청한 뒤 시작한다. 별도 smoke 검증은 결과와 사용 자원을 기록한다.

## 공유 AS2 + PiPER 자산

- `resources/robots/as2piper`는 다음 기준 자산 디렉터리를 가리키는 심볼릭 링크다.

  ```text
  /data/team/users/suhwan/vbc-as2piper/low-level/resources/robots/as2piper
  ```

- 링크와 원본 파일을 먼저 확인한다. 링크 안의 파일을 수정하면 VBC 프로젝트에도 즉시 반영되므로 **링크를 통한 수정·생성·덮어쓰기를 금지**한다. 학습용 URDF와 변환본은 이 프로젝트의 독립 경로에 새 파일명으로 만든다. 링크 경로는 root 소유일 수 있으므로 교체하거나 삭제하지 않는다.
- 현재 기준 자산에 `as2piper_umi_actuated_v7.urdf`가 있다고 가정하지 않는다. 실행 직전 실제 URDF, 메시 상대 경로, joint/DOF 순서, 질량·관성, 관절 제한, TCP, 그리퍼를 조사해 사용할 모델을 명시한다. V7 원본은 보존하고 UMI 형상을 임의 회전·수정하지 않는다.
- **머리 위 PiPER 배치 및 그 배치의 Orin 장착 시각화는 VBC 프로젝트 전용 작업**이며 이 Deep-WBC 프로젝트의 모델로 가져오지 않는다. 이 프로젝트에서는 `as2piper/legged_gym/resources/robots/as2piper/urdf/`의 실제 모델과 학습 설정이 지정하는 장착 구조를 우선 확인한다. 현재 후보인 `as2piper_center_umi.urdf` 및 `as2piper_center_umi_orin64.urdf`는 중앙 장착 모델이며, 설정과 URDF를 확인하기 전에는 학습 모델이라고 단정하지 않는다.
- 기존 모델 측정 기준은 AS2 단독 약 17.640 kg, PiPER/UMI 포함 약 22.456 kg이며 어댑터·체결재는 제외됐다. 실제 사용할 URDF에서 질량과 관성을 다시 합산한다. 팔 접힘 후보 `[0, 0.76, -0.89, 0, 0.45, 0] rad`, 그리퍼 열림 후보 `[+0.049, -0.049] m`도 URDF 한계와 충돌을 확인한 뒤에만 적용한다.

## Unified Policy 구현 기준

- AS2 다리 12 DOF와 PiPER 팔 6 DOF를 정책의 공동 제어 대상으로 삼아 **18개 action이 실제 제어에 적용되는지** 확인한다. UMI 그리퍼의 2개 구동 DOF는 별도 개폐 제어로 유지하며, 정책 action에 포함할지는 별도 근거와 검증 없이는 바꾸지 않는다.
- VBC AS2 포팅은 유용한 자산·보상·환경 참고자료지만 현재 확인된 실행 경로는 팔 action을 0으로 마스킹하고 EE를 DLS IK 및 position drive로 움직인다. 이를 그대로 가져와 Unified Policy라고 부르지 않는다. 실제 action-to-torque/target 경로, 관측, EE 명령, reward gradient 경로를 추적해 팔과 다리가 모두 학습되는지 검증한다.
- Advantage Mixing, Regularized Online Adaptation 등 논문의 구성은 upstream 코드와 실제 사용 여부를 확인한다. 기존 구현에 있다고 가정하거나 명칭만 유지하지 않는다. upstream 대비 변경점, AS2에 필요한 변경, 알고리즘 변경을 분리해 기록한다.
- 원본 reward를 임의로 바꾸지 않는다. 하드웨어 적용에 필요한 변경은 근거와 diff를 남기고, reward/관측/action/제어 변경을 각각 분리해 보고한다.
- 학습 전에 DOF 이름·순서, action/observation 차원, 유한값, joint limits, 팔 토크·제어 포화, 그리퍼 상태, EE FK/Jacobian·command 분포, reset 상태를 자동 검사한다. 이어 소규모 실제 PPO optimizer 업데이트와 rollout을 검증하고, 결과 체크포인트·로그를 확인한 뒤 장시간 학습을 시작한다. 코드나 환경의 smoke 성공은 정책 수렴이나 실제 보행 안정성의 증거가 아니다.

## 런타임 및 검증

- 마지막 확인 환경: Ubuntu 20.04 계열, Python 3.8.10, PyTorch 1.13.1+cu117, CUDA 11.7, A100 MIG 3g.40GB. Isaac Gym은 `/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python`에서 제공된다. 이는 참고값이며 실행 시 다시 확인한다.
- Isaac Gym을 쓸 경우 **`torch`보다 먼저** `from isaacgym import gymapi`를 import해야 한다. `torch`를 먼저 불러오면 바인딩 import 오류가 확인됐다. 시스템 Python이나 VBC/legacy 환경의 패키지를 설치·업그레이드하지 말고 프로젝트별 격리 환경을 사용한다.
- 마지막 확인 시 기본 Python에 MuJoCo, mjlab, Pinocchio가 설치되지 않았다. Isaac Gym 이외 시뮬레이터를 선택하면 해당 환경을 별도로 준비하고 기존 환경은 덮어쓰지 않는다.
- 매 실행 전 GPU 가용성·MIG 메모리, Python/패키지 버전, 실제 asset 경로, 실행할 config 및 W&B mode를 기록한다. 기존 프로세스를 종료하지 않는다.
- 생성 파일은 `suhwan:vbc` 소유, 일반 파일 `664`, 실행 파일 `775`, 디렉터리 `2775`를 사용하고 스크립트는 `umask 0002`로 실행한다. root 소유의 기존 자산 링크 부모 권한은 임의 변경하지 않는다.
- 보고는 한국어로 작성한다. 변경 파일, 재현 명령, upstream 대비 diff, 검증 로그, 체크포인트, 성능 지표, 물리·시뮬레이션 한계를 구분한다. 정적 PD 결과를 보행 성능으로, simulator rollout을 실제 하드웨어 안정성으로 표현하지 않는다.

