# Deep WBC → AS2 + PiPER + UMI 적합성 조사

조사일: 2026-11-09. 기준 지침: 이 프로젝트의 `AGENTS.md`. 정적 소스/XML 분석이며 GPU·시뮬레이션·학습·실기 검증은 수행하지 않았다.

## 판단

**구조적으로 포팅 가능하다. 다만 현재 자산과 기존 VBC 실행 경로를 그대로 사용해 unified policy로 학습할 수 있는 상태는 아니다.** 공식 Deep WBC의 공유 actor backbone + 다리/팔 head, 두 value head, Advantage Mixing, history 기반 adaptation 구조를 보존하고 AS2/PiPER 환경·제어·기구학 계층을 교체하는 방식이 적합하다. 기존 학습 가중치의 직접 사용보다 AS2+PiPER에서 새로 학습하는 접근이 타당하다. 차원이 같아도 기구학·관성·joint 의미·명령 좌표계가 달라 기존 가중치의 성능은 보장되지 않는다.

목표 제어 대상은 AS2 다리 12 + PiPER 팔 6 = 18 action이고, UMI 2 DOF는 별도 개폐 제어다. 이 구조는 upstream의 12+6 head 구분과 맞는다. 팔 6관절을 모두 제어할 수 있다는 것과 6D EE pose 추종을 학습한다는 것은 별개다. upstream 기본 reward는 EE 위치 추종이며 orientation reward는 0이다.

## 근거와 조사 범위

- 공식 upstream: https://github.com/MarkFzp/Deep-Whole-Body-Control
- 프로젝트/논문 진입점: https://manipulation-locomotion.github.io/
- 고정한 upstream HEAD: `8159e4ed8695b2d3f62a40d2ab8d88205ac5021a`.
- 원본 복제: `upstream/Deep-Whole-Body-Control/`. 원본 소스 수정 없음, `git status --short` 출력 없음.
- 핵심 환경: `legged_gym/legged_gym/envs/widowGo1/widowGo1.py`, 설정: 같은 디렉터리의 `widowGo1_config.py`.
- 학습기: `rsl_rl/rsl_rl/modules/actor_critic.py`, `algorithms/ppo.py`, `storage/rollout_storage.py`, `runners/on_policy_runner.py`.
- VBC 참고 실행 경로: `/data/team/users/suhwan/vbc-as2piper/low-level-as2piper/legged_gym/envs/manip_loco/{as2piper_config.py,manip_loco.py}` 및 `low-level-as2piper-gait/.../as2piper_vbc_port.py`. 다른 모든 VBC variant를 전수 검사했다는 의미는 아니다.
- 공유 자산 링크는 `/data/team/users/suhwan/vbc-as2piper/low-level/resources/robots/as2piper`를 가리킨다. 참조 프로젝트 및 링크 내부에 쓰기 작업을 하지 않았다.
- 현재 프로젝트 최상위는 Git 저장소가 아니다. 독립 포팅 소스와 실험을 추가할 때 자체 버전 관리가 필요하다.

## 소스에서 확인한 핵심 사항

### 1. Upstream 18 출력 중 팔 마지막 3개는 기본 설정상 동작에 반영되지 않는다

`widowGo1_config.py`의 `control.action_scale`은 다리 12개 뒤에 `[2.1, 0.6, 0.6, 0, 0, 0]`을 둔다. `widowGo1.py:1262`의 `_compute_torques()`는 이 scale을 action에 곱해 PD torque를 계산한다. 따라서 마지막 3관절은 기본 자세에 대한 PD는 작동하지만 정책 출력이 목표를 변화시키지 못한다.

PiPER에는 6개 모두 0이 아닌 scale을 지정해야 한다. 값은 관절별 가동범위·속도·제어 주기·실제 모터 한계에 근거해 정해야 하며 WidowX scale을 그대로 사용하면 안 된다. 이 변경은 필수 action/control 포팅 변경으로 기록한다.

### 2. 기존 VBC의 팔 경로는 통합 학습 경로가 아니다

참고 `low-level-as2piper/.../manip_loco.py:63`의 `step()`은 다음 순서다.

1. `actions[:, 12:] = 0.`으로 팔 action 제거.
2. EE 오차를 `_control_ik()`에 넣어 팔 위치 목표 계산.
3. 팔 12:18은 `DOF_MODE_POS`, stiffness 400 / damping 40 설정으로 구동.
4. IK 목표를 `set_dof_position_target_tensor()`로 전달.

`low-level-as2piper-gait/.../as2piper_vbc_port.py:75`는 `ManipLoco`를 상속하고 `step(actions.clone())`만 위임한다. 같은 gait 경로의 `manip_loco.py:69,93,480`에서도 팔 마스킹, IK 목표 계산, position drive를 확인했다. 따라서 검사한 두 경로 모두 팔을 정책 action으로 제어하는 unified policy가 아니다.

통합 정책에서는 `policy action → 18 joint position residual → PD torque → physics → locomotion/EE reward → PPO advantage`가 이어져야 한다. 시뮬레이터를 역전파하는 방식은 아니며 PPO의 log-probability와 advantage를 통해 학습한다. IK를 목표 가용성 진단에 사용하는 것은 가능하지만, 정책 팔 출력을 대체하는 actuator 경로로 유지하면 목표한 unified policy가 아니다.

### 3. Advantage Mixing과 ROA 관련 구현은 실제로 존재한다

- `actor_critic.py`: 공유 actor와 다리/팔 head, 두 critic 출력. `get_actions_log_prob()`가 다리 12개와 팔 6개 log-prob를 각각 합쳐 2차원으로 반환한다.
- `rollout_storage.py`: reward/value/return/advantage/log-prob가 모두 마지막 차원 2다.
- `ppo.py:update()`: `A_leg + α A_arm`, `A_arm + α A_leg`를 각각의 PPO ratio에 적용한다. 일반적인 scalar reward PPO로 교체하면 이 구조를 잃는다.
- `ppo.py`: privileged encoder와 history encoder latent 간 regularization, 별도 history optimizer와 `update_dagger()`가 있다.
- `on_policy_runner.py`: `dagger_update_freq`마다 history encoding rollout 및 history encoder update를 실행한다. 그 외에는 PPO update다.
- 실제 배포는 `hist_encoding=True` 경로를 사용하고 simulator의 mass/friction/motor-strength 정답을 요구하지 않아야 한다.

기본 `RESUME=True`이므로 새 학습에는 `resume=False`뿐 아니라 mixing/priv-reg schedule의 fresh-training 분기도 일관되게 바꿔야 한다. torque supervision과 adaptive arm gains는 기본 config에서 False이며 필수 활성 기능처럼 취급하지 않는다. adaptive gains를 켜면 팔 gain 출력이 추가되므로 18-action 기준과 달라진다.

## 자산 검사 결과

재현: 프로젝트 루트에서 `python tools/audit_assets.py > reports/asset_audit.json`.

XML에서 movable joint 수, 질량 합, 상대 mesh 존재, 관성 텐서 양의 정부호 여부, 후보 팔/그리퍼 자세의 joint limit을 검사했다. XML 순서는 Isaac Gym의 로딩 후 DOF 순서와 구분했다.

| 자산 | XML DOF | 질량 합 kg | 판단 |
|---|---:|---:|---|
| 공유 `as2piper.urdf` | 18 | 21.809554 | UMI 2구동 DOF 목표에 맞지 않음. mount `(0,0,0.15)` |
| 공유 `as2piper_umi_v7_mesh_seated_plate_only.urdf` | 20 | 22.727724 | 기존 장착 후보이며 head 좌표 모델이 아님 |
| 공유 `as2piper_umi_v7_mesh_seated_profiles_plate.urdf` | 20 | 22.867724 | 기존 장착 후보이며 head 좌표 모델이 아님 |
| 참고 학습용 `low-level-as2piper/.../as2piper_plate_training.urdf` | 20 | 22.727724 | TCP fixed joint에 `dont_collapse="true"` |
| 참고 `low-level-as2piper/.../as2piper_umi_actuated_v7.urdf` | 20 | 22.455564 | 원형 V7. mount `(0,0,0.15)` |

공유 링크 내부에는 `as2piper_umi_actuated_v7.urdf`가 실제로 없다. 다른 학습 variant의 resources에는 존재하므로 경로를 혼동하면 안 된다. 전체 검사 10개 URDF에서 상대 mesh 누락과 양의 정부호가 아닌 관성은 발견되지 않았다. 이는 관성의 실제 정확성·삼각 부등식·형상 접촉 검증이 아니다.

팔 접힘 후보 `[0,.76,-.89,0,.45,0]`와 gripper `[+.049,-.049]`는 검사한 모델에서 해당 joint가 존재하는 경우 limit 이내다. self collision, 토크, 지면 접촉, 케이블 간섭은 미검증이다.

PiPER 팔 URDF limit은 joint1 ±2.618, joint2 [0,π], joint3 [-2.967,0], joint4 ±1.745, joint5 ±1.222, joint6 ±2.967 rad이고, 현재 URDF effort는 6개 모두 100 Nm, velocity는 5 rad/s다. 이 값은 파일의 선언값이며 실물 모터의 검증된 운전 한계가 아니다. 특히 100 Nm를 하드웨어 근거 없이 학습 torque limit로 확정하지 않는다. AS2는 hip/thigh 60 Nm·24 rad/s, calf 90 Nm·16 rad/s로 선언되어 있다.

그리퍼 limit은 joint1 `[.0168,.05]`, joint2 `[-.05,-.0168]` m다. upstream의 gripper torque=0을 그대로 쓰면 열림 유지 제어가 되지 않으며, `default * uniform(.8,1.2)` reset을 `.049`에 적용하면 `.0588`까지 나와 limit을 넘는다. 그리퍼 reset은 별도로 하고 개폐 위치 제어와 힘 제한을 둬야 한다.

## 변경해야 하는 부분

| 우선순위/분류 | 변경 위치 | 필요한 변경과 이유 |
|---|---|---|
| P0 자산 | 프로젝트 독립 `resources` 경로의 새 URDF | 20 DOF UMI 모델에서 시작해 head mount, adapter 질량/관성, collision, TCP를 일관되게 정의. 공유 링크에 쓰지 않음 |
| P0 제어 | 포팅 환경 `step`, `_compute_torques`, `_create_envs` | 팔 마스킹·IK actuator 경로 제거. 다리/팔 18개에 action 적용. effort PD 또는 실제 PiPER 인터페이스와 일치하는 policy position-target 방식 중 하나로 명시. 그리퍼만 별도 구동 |
| P0 action | config 및 DOF 매핑 | 18개의 scale·순서·gain·limit를 명시. 6개 팔 scale 모두 유효. action→target→torque에 saturation/delay 반영 |
| P0 이름/인덱스 | DOF reorder, foot/contact mapping | Go1/WidowX 이름 하드코딩을 AS2/PiPER 이름 기반 매핑으로 교체. 실제 simulator DOF 목록 assert. 발은 정확히 4개인지 확인 |
| P0 reset | `_reset_dofs`, root/EE/history reset | 팔·다리 limit 내부 샘플링, gripper 별도 reset. reset 후 yaw/EE goal/history/action delay cache 일관성 검사 |
| P0 기구학 | EE body, FK/Jacobian, mass-matrix slice | `wx250s/ee_gripper_link`, `[-8:-2]`, `[-9:]` 같은 원본 body/DOF 가정을 제거. UMI TCP를 유지하고 offset/Jacobian을 검증 |
| P0 명령 | `goal_ee`, `_resample_ee_goal`, `collision_check` | PiPER reach·head 장착·실제 TCP 기준으로 분포와 궤적을 재계산. 몸통·머리·다리와 팔 전체 충돌 검사. endpoint box 검사만으로 가용 궤적을 보장하지 않음 |
| P0 관측 | `compute_observations`, normalization, history | joint 순서·단위(rad/m), 목표 좌표계, delay/history를 배포와 일치. 기본 76 proprio + 24 priv + 10 history = 860을 유지할 수 있지만 런타임 concat으로 assert |
| P1 환경 | 종료/지형/초기 높이 | AS2의 정상 서기·숙이기 범위로 재검토. 원본 z threshold .325 m는 crouch 목표와 충돌할 수 있음 |
| P1 DR/ROA | mass/friction/motor/delay와 latent 관측 | AS2/PiPER/UMI/adapter·payload·모터·센서 범위로 보정. 원본 friction [-.5,3]을 그대로 쓰지 말고 물리적인 범위 사용. priv 관측과 DR 값의 대응 유지 |
| P1 학습 | fresh config, registry, train/play/export | AS2 task 등록. resume 및 두 schedule의 fresh 분기 설정. 외부 VBC의 rsl_rl이 import되지 않도록 분리. W&B disabled/offline 기본값 |
| P2 하드웨어 | joint/state/command adapter | PiPER 제어 모드·실제 주기·토크/속도/위치 limit·지연·상태 timestamp 확인. simulation과 같은 actuator 의미로 연결 |

`widowGo1.py:1279`는 18 DOF 벡터의 `-8` 위치, 즉 index 10을 wrap하지만 관측의 20 DOF 벡터에서 `-8`은 index 12다. 포팅 시 음수 인덱스 wrap을 제거하고 continuous joint에만 이름으로 적용해야 한다. PiPER 6개는 bounded revolute이므로 무조건 [-π,π] wrap하면 안 된다.

TCP는 현재 `piper_gripper_base`에서 local z `0.183851719307 m`에 있는 `piper_umi_nominal_tcp`다. 정책의 EE 목표/관측/reward/평가지표가 이 정의를 공유해야 한다. fixed-joint collapse로 TCP가 사라지면 `dont_collapse`를 유지하거나 부모 pose와 offset으로 재구성한다. offset을 재구성하는 경우 Jacobian의 선속도 행도 각속도×offset 항을 반영해야 한다. 그리퍼 개폐 시 실제 접촉점과 nominal TCP의 관계도 확인한다.

Upstream EE frame은 world의 `[base_x, base_y, 0.53]`과 base yaw로 정의되며 base z/roll/pitch를 그대로 따라가는 body frame이 아니다. 이는 다리로 높이를 바꿔 EE 목표를 달성하는 데 영향을 준다. head mount 원점으로 무조건 교체하기 전에 yaw/높이 불변 기준의 의미를 유지할지 결정하고 sampling/reward/시각화에서 같은 변환을 사용해야 한다.

## Head mount 정합성

참고 `mujoco_mount_compare/compare_as2_piper_mounts.py`의 head 모델은 `piper_base_link`를 AS2에 직접 `(0.22435,0,0.1319)`로 붙이고 adapter를 제외한다. 원형 V7은 `(0,0,.15)`, 현재 참고 학습 URDF는 `(-.02,0,.08202847822)`, 공유 forward plate-only URDF는 `(.00500000089,0,.08202847822)`다. 따라서 현재 학습 URDF를 가져오면 선택된 head 모델과 다른 기구학을 학습한다.

이 차이는 configuration의 `arm_base_offset`만 바꿔 해결할 수 없다. URDF의 실제 fixed-joint transform, TCP FK, collision, CoM/관성과 목표 frame을 함께 맞춰야 한다. 선택된 밑면 중심 `(.2151,0,.1319)`와 mesh-origin 보정 후 base 원점 `(.22435,0,.1319)`를 구분한다. 기계 체결면·볼트·강도·간극이 검증된 mount로 표현하지 않는다.

## Reward와 알고리즘 변경의 구분

우선 원본 locomotion/arm reward 수식과 가중치 및 두 reward channel을 보존하고, joint/TCP/index 매핑과 하드웨어 제약을 교체한다. command 범위, scale/gain/limit, reset/termination/DR 변경은 각각 별도 diff로 관리한다. EE sphere error scale은 command 범위에서 계산되므로 분포 변경이 reward normalization에도 영향을 준다는 점을 기록한다.

6D pose 추종이 필요하면 upstream에서 0인 orientation reward를 활성화하고 orientation 명령 분포를 설계해야 한다. 이는 단순 자산 포팅을 넘는 task/reward 변경이다. crouch ground reach, dragging/payload 외력, gripper grasp 학습도 별도 task 확장으로 분리한다. 기존 VBC의 reward·gait schedule을 원본 Deep WBC에 한꺼번에 섞지 않는다.

Advantage Mixing, 공유 actor/분리 head, 두 critic, ROA history regularization은 유지할 수 있다. PiPER의 유효 action 경로를 만드는 데 PPO 자체를 바꿀 구조적 이유는 발견하지 못했다. 다만 이것은 학습 수렴 보장이 아니며 두 reward 그룹과 gradient가 실제 업데이트에 쓰이는지 검증해야 한다.

## 구현 이후의 통과 기준

1. 독립 환경에서 Isaac Gym을 torch보다 먼저 import하고, Python/package/GPU-MIG 상태·asset hash·config·W&B mode 기록.
2. 실제 simulator에서 20 DOF 이름/순서, 18 action/observation 크기, finite 값, limit·초기 충돌·gripper 상태 확인.
3. 각 action에 작은 개별 perturbation을 넣어 대응 joint target/torque가 변하는지 18개 모두 검사. 팔 출력에 0 scale·마스킹·IK 덮어쓰기가 없는지 확인. torque saturation 비율 및 joint 속도 기록.
4. TCP FK와 simulator pose 비교, Jacobian finite difference 검증, EE sampling/궤적 충돌·지면 도달성 검증. reset 직후 stale frame/command/history가 없는지 확인.
5. 소규모 rollout + 실제 PPO optimizer update에서 두 head gradient·parameter 변화, finite loss, 두 reward/advantage, ROA latent loss 및 history 추론 확인. checkpoint save/load와 배포 관측 경로 확인.
6. 이 검증 뒤에 요청된 장시간 학습 진행. 보행 속도 오차·yaw 오차·EE 위치/각도 오차·실패율·토크 포화·발 접촉을 고정 seed/명령으로 평가. adaptation 및 mixing ablation은 별도 실험.

현재 성능 지표와 checkpoint는 생성하지 않았다. 정적 검사 통과는 로딩·보행 수렴·실기 안정성의 증거가 아니다.

## 이번 생성 파일

- `upstream/Deep-Whole-Body-Control/`: 공식 원본 보존용 clone.
- `tools/audit_assets.py`: 표준 라이브러리 기반 read-only 자산 검사.
- `reports/asset_audit.json`: 10개 자산의 SHA256/DOF/limit/질량/mesh/관성 검사 결과.
- 이 보고서. 포팅 코드·reward·공유 자산·기존 학습 환경은 변경하지 않았다.
