# Crouch / pitch-down 감소 원인 감사

## 결론

- 감소 자체는 확인. 기존 64초 대표 영상의 바닥 구간: 전방 pitch 6.17→1.57°, 높이 28.69→29.67cm. 같은 trajectory의 추가 32초·8환경 진단도 약 6.01→1.52°로 재현.
- 가설1의 직접 효과(목표 전체/그리퍼 방향이 body pitch와 함께 회전)는 코드와 다름. 가설2의 균등 하중 강제도 없음. 70N 비용이 한 원인일 가능성은 있지만 주원인이라고 단정할 근거는 부족.
- 현재도 앞발 Fz 비율 약 66.5%로 이전 약 67.0%와 거의 동일. 이전과 같은 3발 하중 지지가 남음. 몸통을 덜 기울이도록 하중이 균등화되었다는 설명은 실측과 맞지 않음.
- 직접 보이는 절충은 base-height/default-leg-pose 유지 이득과 EE 오차의 교환. 현재는 높이/stand-still 이득이 커 EE 오차가 증가해도 즉시 보상에서 유리함. 이는 관측된 절충이며, 단일요인 재학습을 하지 않아 학습 과정의 인과 원인은 확정하지 않음.
- 기존 tilt와 네 발 접지는 양립 가능한 기구학 사례가 있음. 현재 카메라 URDF에서 기존 6개 자세의 몸통/팔을 유지하고 RR 다리만 풀어 4발 지면 높이를 맞출 수 있었음. 동역학/토크 인증은 아님.

## 추가 평가 조건

- 두 최종 45k checkpoint, nominal flat, seed1, DR/push OFF, 정지 명령. 기존 ground64의 앞 32초 위치/방향 궤적 그대로. 8환경/정책, 50Hz 기록. 바닥 통계는 목표 높이≤0.16m 및 첫 2.2초 이후.
- 학습 당시 baseline 200N URDF/source가 보존된 github-export의 native baseline 환경 사용. 이전 원본 파일을 덮어쓰지 않았으며 training manifest 13개 source hash 일치 확인. 현재는 native deploy 소스와 manifest hash 일치 확인.
- 시작 시도는 32환경/64초였으나 공유 GPU 부하를 줄이기 위해 내가 새로 만든 진단 프로세스만 종료. partial 기록 보존. 보고 수치는 완료된 8환경/32초 시험만 사용. 기존 학습 프로세스 종료 없음.
- reward는 캐시된 실제 계산값을 읽었음. 상태를 바꾸는 reward callback 재호출 없음. force 식을 raw force에서 재계산하여 실제 weighted term과 일치 검증.
- /100 이전 weighted 수치. 실제 step reward는 표의 1/100. 비율 비교는 같음.

## 관측값

|항목|이전 200N 45k|현재 70N 45k|
|---|---:|---:|
|전방 pitch 평균(°)|6.0052|1.5173|
|몸통 높이 평균(cm)|28.8525|29.9819|
|EE 위치 오차 평균(cm)|1.8103|2.5557|
|앞발 Fz 합 평균(N)|152.9657|150.5351|
|뒷발 Fz 합 평균(N)|75.3604|75.7420|
|앞발 Fz 비율(%)|66.9944|66.5269|
|발 force norm P99(N)|127.6917|118.0038|
|FL_foot Fz(N)|38.472|40.055|
|FR_foot Fz(N)|114.494|110.480|
|RL_foot Fz(N)|75.360|75.742|
|RR_foot Fz(N)|0.000|0.000|

두 최종 정책 모두 추가 32초 시험 실패 reset 0. Fz 비율은 양의 수직 force를 합산한 비율. Force reward 자체는 xyz norm을 사용. 시뮬레이션 force이며 실물 foot sensor 값 아님.

## 1. 좌표계 가설

이전:
```text
goal_world = base_position + R_body * arm_base_offset + R_yaw * sphere_vector
goal_pitch = arm_induced_pitch - sphere_elevation + orientation_delta
```
현재:
```text
goal_world = [base_x, base_y, local_ground_z] + R_yaw * (virtual_center + sphere_vector)
goal_pitch = arm_induced_pitch - sphere_elevation + orientation_delta
```
- 이전의 R_body는 arm-base offset에만 적용. sphere_vector는 yaw만 반영하며 그리퍼 방향에도 body pitch 항이 없음. 따라서 목표 전체를 body와 함께 회전한 모델이 아님.
- 이전 중심은 실제 body 높이를 1:1로 따름. body 높이를 고정하고 nose-down 10°이면 arm-base offset에 의해 중심이 약 40.96mm 내려가고 19.50mm 앞으로 감. 이것은 기하 계산, 학습 원인 증명은 아님.
- 수직 몸통 이동만 보자면 이전 좌표계에서는 실제 EE와 목표가 같이 움직일 수 있어 높이를 낮추는 것만으로 EE 위치 오차가 줄지 않음. 현재 지면 고정 목표는 몸통 이동을 통해 오차를 줄일 수 있는 구조.
- 이번 64/32초 시연에서는 `_update_curr_ee_goal`을 prescribed world 목표로 덮어썼음. 이전/현재 target xyz와 quaternion 일치 확인. 센터 함수는 구면 표현 재계산에만 사용되고, Actor는 실제 arm-base 기준 target xyz를 받음. 그러므로 시연 중 목표가 body를 따라 내려간 직접 효과는 없음.
- 학습 시 sampling 좌표계가 달랐던 영향은 여전히 후보. 또한 범위가 r0.40~0.48/고도0.10~0.50rad에서 r0.35~0.80/고도−72~60°로 크게 달라졌음. 고정 좌표계와 작업영역 확대를 분리한 학습 비교는 없음.
- 바닥/물체 기준 목표를 유지하려면 현재 invariant 좌표계를 보존하는 쪽이 타당. 이전 moving target을 복구하는 것은 지면 목표 안정성과 충돌함.

## 2. 70N 가설

```text
R_force = -0.001 * sum_i max(norm(F_i) - threshold, 0)
```
- 첫 2초 이후 적용. 70N은 hard force limit이 아님. force variance·균등 하중·pitch 각도 항이 없음. 70N 초과 force를 내는 자세도 가능하고 실제로 유지됨.
- 계산 예: [57.5,57.5,57.5,57.5]N 및 [70,70,45,45]N은 모두 비용0. [80,80,35,35]N은 −0.020. 정확한 균등 배분을 요구하지 않음.
- 명목 23.430kg의 무게는 약229.85N. 네 발 평균57.46N. 70N은 정적 평균 대비22% 정도 여유라 전방/측방 편중에도 비용이 생길 수 있음. 앞의 두 발 합140N은 순수 수직 정적 가정에서 전체의60.9%. 실측은 가속도·그리퍼 접촉 등이 있어 이 계산을 강제 한계로 해석하지 않음.
- 기존 crouch force를 70N으로 후처리하면 −0.050242, 현재 crouch force는 −0.046388. 같은 70N에서 두 자세의 비용 차이는 +0.003854로 작음. 같은200N에서는 둘 다0.
- 실제 앞발 지지율67.0→66.5%, force 분배38/114/75/0→40/110/76/0N. 하중 균등화가 pitch를 못 하게 했다는 직접 설명은 지지되지 않음. 학습 전반의 soft bias는 배제할 수 없음.

## 3. 확인된 보상 절충

|Weighted reward|이전 실제|현재 실제|현재−이전|
|---|---:|---:|---:|
|leg/base_height|-0.179410|-0.122938|+0.056472|
|leg/stand_still|0.924137|0.940381|+0.016245|
|leg/torques|-0.022913|-0.017536|+0.005377|
|arm/tracking_ee_world|0.757666|0.744456|-0.013210|
|leg/feet_contact_forces|0.000000|-0.046388|-0.046388|

- 높이 target0.3244069m, scale−5는 동일. 현재가 몸통을 약1.13cm 높게 유지하여 높이 비용 약0.05647을 줄임. 기본 다리각에 가까워 stand-still +0.01624, torque +0.00538. EE term 손실은 −0.01321.
- EE reward는 0.8*exp(−2*L1_error/1.0). 바닥 오차1cm 개선이 주는 최대 즉시 이득은 약0.016. 몸통 높이를 target에서 추가1cm 낮추는 비용은0.05. 순수 수직 이동의 계산이며 실제 PPO 학습 gradient/tilt 비용과 동일하지 않음.
- 같은200N으로 후처리해도 즉시 leg+arm 평균은 이전4.91307 / 현재4.96733. 같은70N에서는 이전4.86283 / 현재4.92094. 현 상태 표본에선 200N으로만 복구해도 upright의 보상상 이점이 남음. PPO 최적해나 인과 기여도를 증명하는 수치는 아님.
- 두 run의 pitch termination은0.8rad(45.84°), height termination0.1m로 동일. 이번6° 전방 기울기나 약0.29m 높이를 막는 termination 아님. orientation scale0, roll만−2이므로 직접 pitch-flat 패널티도 없음.
- PPO에서 최종 leg advantage에 arm advantage를 mixing ratio1로 합침. EE reward가 다리 정책으로 전달되지 않아서 생긴 문제는 아님. source/PPO 변경 없음.

## 4. 팔·발 위치 결과

- 기존64초 대표 환경에서 바닥 구간 arm joint2 평균2.773→2.971rad. joint4가 한계0.02rad 이내인 비율18.6→42.6%. 현재가 팔 관절에 더 의존하고 관절여유가 줄어든 결과와 일치. 이것이 최초 학습 원인이라는 증거는 아님.
- 팔 target slew3rad/s, 모델 velocity3rad/s 및 camera 약0.102kg가 함께 달라짐. 25Hz 실측 관절 차분 속도는 대부분3rad/s 이하이나 전달 target slew를 직접 기록한 것은 아니므로 filter 영향 배제는 불가.
- 추가32초 바닥 구간 RR sole 간격 평균 이전29.81mm / 현재49.06mm; P95 이전45.87mm / 현재55.05mm. 평지에서 구 중심 z−0.028m, collision offset0으로 계산. 다른 세 발의 거의0 또는 미세 음수 값은 PhysX 접촉 수치/미세 관통 수준.
- 앞서 논의한 stop max+tanh 식에 lambda0.2를 후처리로만 대입하면 이전−0.10435 / 현재−0.15929. 실제 추가/학습하지 않았고, 사용자가 최종 선택할 식/scale로 확정한 것이 아님. 별도 발 들림 비용은 하중 균등화와 구별되는 직접 신호.
- 이전 자세도 RR이 떠 있으므로 이전 crouch를 그대로 복구하는 것만으로 네 발 지지가 완성되지는 않음.

## 5. Tilt와 4발 접지의 기구학 양립

- 현재 camera URDF로 이전12/15/18/21/24/27초의 몸통과 팔 자세를 유지. RR의 xy는 그대로 두고 z만 구 중심 높이0.028m로 내리는 3DOF leg IK를 오프라인 계산.
- 6/6개 모두 관절한계 내에서 네 발 지면 간격±1mm 이내. EE 위치와 torso pose 변경0.
- 이는 앞다리를 굽힌 자세와 RR 내림이 기구학적으로 양립할 수 있는 예. 계산된 지지다각형/CoM 투영은 기하 진단이며 동적 안정성·토크·충돌·실기 안정성 보장은 아님.

## 적용 권고 / 다음 단계

1. 가상 중심의 height/roll/pitch invariant는 유지. 이동하는 지면 목표로 복귀하지 않음.
2. 현재70N을 즉시 주원인으로 단정하거나200N만 복구해서 crouch가 돌아온다고 가정하지 않음. threshold는 고정 checkpoint 추론 입력이 아니므로 바꾸기만 해서는 현재 policy 행동이 바뀌지 않음.
3. 사용자가 설계한 발 들림/유효 접지 reward를 별도 항으로 추가하는 방향은 목적에 맞음. 균등 하중을 강제하지 않고 RR의 지면 접근/접촉을 직접 다뤄야 함. 확정 수식과 scale을 확인한 뒤 단일변수로 짧게 재학습·평가하는 것이 다음 검증.
4. 그 후에도 바닥 작업에서 tilt가 부족하면, 바닥 EE 목표 조건에서만 base-height/default-pose 유지 압력을 완화하는 안을 검토. 기존 일반 보행·정지 설정을 광범위하게 바꾸거나 pitch 각도를 무조건 고정하지 않음. 범위와 scale은 검토 후 결정.
5. 200N 복구의 효과를 따로 확인하려면 동일한 현재 URDF·sampling·초기 가중치·seed에서 threshold만 바꾼 재학습 비교가 필요. 새 발 reward와 threshold를 동시에 변경하면 원인 분리가 안 됨.

## 산출물 / 보존

- recorded_pose_summary.json / recorded_pitch_height_45k.png: 기존64/36초 기록, 20k/30k/45k 대표 환경 비교.
- previous200N_32s/, current70N_32s/: 추가 시험 raw states·forces·foot xyz·캐시 weighted reward·metadata·source hash. optimizer update0.
- force_summary.*, reward_summary.*, reward_tradeoff.json, foot_lift_posthoc.json, analytic_checks.json, arm_configuration_diagnostics.json.
- tilt_four_contact_kinematics.json: RR-only IK 결과 및 제한.
- 학습 코드·reward·PPO·DR·URDF·기존 checkpoint 수정 없음. 기존 B1 baseline 수정/중지 없음. 권고는 미적용 상태.
