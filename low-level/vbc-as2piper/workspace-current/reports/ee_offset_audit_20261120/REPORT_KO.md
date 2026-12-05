# EE offset 증가 원인 분석

## 판단

- 정지에서만 커진 것은 아님. 기존 중앙 EE 평지/rough 평가에서는 이동·회전도 증가. 반면 vy=0의36초 바닥+보행 시연에서는 현재가 약간 개선. 명령/자세에 따라 달라지는 오차이며 일률적 TCP translation offset이 아님.
- 64초 world-fixed 바닥 시연의 고정 목표55~57초에서는 X 오차가 약8.3→26.5mm로 증가하고 Z 오차는 약8.5mm로 같음. 실제 EE 변동은0.1mm 미만 수준이라 목표를 따라가는 속도 지연만의 문제 아님.
- 고정 베이스에서 정책·학습 없이 기존 몸통/팔 자세와 현재 자세를 넣고 같은 current-camera asset·원본400/40·원본DLS로 시험하면1.164→2.715cm 오차가 재현. 학습 수렴/ROA 없이도 해당 오차가 발생함.
- 직접 확인된 근접 원인은 현재 자세의 손목 near-singularity/한계 근접과 중력 하중 하에서의 DLS+PD 정적 편차. 같은 gain400/40이어도 관절 자세/Jacobian에 따라 Cartesian 오차가 다름.
- 새 slew3rad/s 및 PhysX velocity3→이전5 복귀는 이 정적 hold에서 차이가 사실상 없었음. 카메라 제거 효과는 현재 자세에서 약1.14mm. 이 두 변경만으로 약16mm의 증가를 설명하지 못함.
- Sampling/좌표계 변화가 어떤 자세를 학습하도록 했는지는 상류 원인 후보. 범위만 바꾼 matched 재학습은 없어 단독 인과로 확정하지 않음. 특히 고도각 확대는 위치뿐 아니라 기존 식을 통해 default orientation pitch 분포도 확대했음.

## 1. 정지에서만 증가했는가

|시나리오·45k|이전 EE 평균(cm)|현재 EE 평균(cm)|
|---|---:|---:|
|동일 world 목표 정지64초|1.9329|2.5290|
|바닥+보행36초, vy=0|2.3853|2.2809|
|중앙 EE flat/stand|1.5388|1.6449|
|중앙 EE flat/forward|1.5248|1.6937|
|중앙 EE flat/turn|1.5347|1.6611|
|중앙 EE flat/forward_turn|1.5384|1.7514|
|중앙 EE rough/stand|1.5471|1.6820|
|중앙 EE rough/forward|1.5578|2.2622|
|중앙 EE rough/turn|1.5613|1.7777|
|중앙 EE rough/forward_turn|1.5716|2.1330|

- 64/36초 수치는 기존metadata에 저장된 8 replica 결과. 별도 오차성분/관절 시계열은 표시 대표 환경1개 기록을 분석.
- 중앙EE 평가는 sphere command 수열/명령/환경수는 같아도 goal center가 달라 실제 world 목표가 완전히 같지 않음. 이전의 body-height 움직임은 목표에도 공통 반영되어 일부 오차가 상쇄됨. 현재는 지면 기준 높이를 유지해야 하므로 rough 이동 시 더 어려운 시험.
- 64초 정지는 xyz/rpy world 목표를 두 정책에 동일하게 강제. 이 비교에서 목표좌표계 변경이 평가 중 offset을 직접 더한 효과는 없음.
- 36초 이동은 두 모델 모두 goal xy가 실제 body xy/yaw를 따라가며 z만 지면 고정. velocity command는 같지만 실제 이동/heading이 달라 world xy 경로가 완전히 같은 시험은 아님.

## 2. 고정 목표의 오차 성분

|55~57초 대표 환경|이전|현재|
|---|---:|---:|
|목표−실제 X(mm)|8.291|26.505|
|목표−실제 Y(mm)|0.348|0.851|
|목표−실제 Z(mm)|8.584|8.471|

- 목표 고정[0.58,0,0.01]m, orientation pitch3.05rad. 목표 xyz 변화0, 실제 위치 표준편차 약0.01~0.07mm.
- 현재는 주로 전방으로 덜 뻗은 채 멈춤. 일정한 offset처럼 보이지만 목표/자세가 달라지면 크기·방향이 바뀌는 상태 의존 정적 편차.

## 3. 변경 항목과 실제 효과

|항목|변경|판단|
|---|---|---|
|TCP/공통 관절 변환|공통TCP/arm transform 동일, camera assembly 추가|공통URDF diff와 FK 확인. 새 TCP translation offset 추가 근거 없음|
|목표 중심|actual arm base→height/roll/pitch invariant|native sampling 과제 변경. world-fixed 시연의 목표는 동일|
|EE sampling|r .40~.48→.35~.80, 고도 .10~.50→−72~60°, yaw ±.25→±1.2rad|더 넓은/전신이 필요한 과제와 자세 분포로 변경|
|Default orientation|식/arm_induced_pitch는 그대로, 입력 고도각 범위가 확대|default pitch 후보가 약112~135°→81~213°로 함께 확대. delta±4.6°/거절 이전 값|
|Arm control|새 목표slew3rad/s, 모델velocity5→3|고정 hold에서는 slew clip0, 이전 방식과오차동일. 전체 trajectory 중 branch 선택 영향은 이 시험만으로 배제 못 함|
|질량/충돌|camera+mount 약0.102kg 추가|고정 시험 camera 제거 시 현재오차2.715→2.601cm. 작은 요인|
|Reward|force200→70, 나머지scale동일|균등하중 강제 아님. 이전 감사에서 height/default-pose 이득과 EE 오차 절충 확인|
|PPO/Obs/History|core 동일,755/737, orientation3칸0 유지|단순 dimension/normalization 변경 오류 근거 없음|

고도각 확대에 따른 orientation 변화는 새 바닥pitch 연동식을 추가해서 생긴 것이 아니라, 기존 `default_pitch = arm_induced_pitch - sphere_elevation`의 입력 범위가 달라져 발생한다. 실제 accepted 분포는 collision/height rejection을 거치므로 위 후보 범위가 그대로 균등 분포라는 뜻은 아니다.

## 4. Frozen-base PhysX 대조 시험

- 55.5초의 이전/현재 torso·leg·arm 상태를 각각 고정 베이스에 배치. 같은 goal position/orientation. 각12초, 마지막4초 집계. policy/optimizer 없이 원본DLS와PhysX position drive만 실행.
- torso와arm초기상태를 함께 바꾼 비교이므로 torso pitch 하나만의 효과라고 해석하지 않음. 실제로 선택된 몸통·팔 구성의 제어오차 재현이다.
- Fixed-base Jacobian은 root행을 제외하므로 tcp_index−1을 사용. 원본 floating-base 코드의 tcp_index와 구별. 각 모델body/joint mapping 일치검증.

|팔 경로|이전 자세 오차(cm)|현재 자세 오차(cm)|
|---|---:|---:|
|현재400/40·slew3|1.1639|2.7153|
|slew 제거·모델velocity5|1.1639|2.7153|
|camera 제거·400/40|1.0629|2.6014|
|다른6D IK해에서시작·400/40|1.4665|1.7140|
|진단용Kp800/Kd40|0.3374|1.5983|
|진단용위치IK만·400/40|1.4229|1.6260|

- 800 gain/position-only/alternate seed는 진단용. 실제학습설정에 적용하지 않음. 방향제약제거가 모든 자세에서 더좋았던것도 아니므로 배포수정으로 권고하지 않음.
- 같은 현재 torso에서 다른 IK seed를 사용하면2.715→1.714cm. 따라서 고정된TCP차이보다는현재선택된팔branch/자세의영향을확인.
- 원시 관절/pose/clip/Jacobian/접촉력은fixed_base_physx.npz에보존.
- 최초 fixture 구성에서 env origin을중복더한 trial은invalid_origin 파일로격리했고어떤수치/결론에도사용하지않음. 유효시험에서는actorbase실측frame으로목표를정렬하고검증. 기존학습의좌표오류가아님.

## 5. 정적 오차가 생기는 제어 구조

```text
dq_ik = J^T * inverse(J*J^T + 0.05^2*I) * [position_error, orientation_error]
q_target = clamp(q_measured + dq_ik)
tau_position_drive ≈ 400*(q_target - q_measured) - 40*qdot
```
- 매tick measured q에 IK 증분을 더한다. EE error0이고qd0이면dq_ik0→PD spring torque0. 중력/외력이있으면그부하를지탱할관절target차이가필요하므로EE error가남는정적평형이가능.
- 원본B1 계열에서상속한구조. 이번에gain/IKdamping을바꾼것은아님. 새pose에서Cartesian유효강성과조건수가달라져편차가커질수있음.
- 고정시험native arm joint2의평균target−actual 차이는이전자세−0.02231rad / 현재−0.02274rad. spring torque proxy는−8.93 / −9.09Nm. 같은pose의MuJoCo정적중력항은약−8.82 / −8.95Nm로근접. 이때팔/그리퍼의net 접촉력은검출되지않음.
- Kp만800으로진단하면관절target차이가약절반이되고현재위치오차2.715→1.598cm. 부하하PD정적편차가실제기여함을지지. 물리적고정gain800이실기적합하다는뜻은아님.

## 6. 손목 singularity / 방향 / 한계

- 대표고정목표에서현재q5가약0rad이며q4는+100°한계에근접. 별도정지64초바닥구간 q4가한계0.02rad 이내인비율18.6→42.6%. 현재가더제한된팔구성을사용.
- Frozen native fixture의최소Jacobian singular value:이전자세약0.00240 / 현재약0.000288. 단위가섞인controller 원본J의수치비교이며하드웨어보편임계값은아님.
- 같은고정몸통에서원래DLS를이상적인qposition update로반복하면일부자세에잔여오차가남음. 반면다른seed의bounded6D search는55.5초중앙목표를거의0오차로풀었음. 도달불가영역전체가아니라arm configuration/branch/제어정적오차문제도있음.
- 먼바닥24초목표에서는현재고정몸통의원본DLS residual약2.20cm, bounded search best약0.45cm. 원래policy가더좋은전신자세를택하면개선할여지가있으나현재자세에서는범위/방향/관절한계도일부작용.
- DLS가6D orientation을추종하지만policy observation의orientation3칸은기존처럼0, orientation reward도없음. 이전부터있던구조이나sampling 고도각확대로숨겨진orientation분포가넓어진점은학습설계상검토대상. 주원인이라고확정한것은아님.

## 7. Sampling 확대와 수렴 해석

|학습마지막1000iteration EE 평균(cm)|20k|30k|45k|
|---|---:|---:|---:|
|이전200N|1.9607|1.9580|1.9292|
|현재70N|4.4714|4.4195|4.3528|

- 현재는4.47→4.42→4.35cm로완만하게변화. 수렴부족만으로설명하기보다서로다른과제분포에서다른절충상태에머무는해석과일치. 추가학습의효과가0이라고증명한것은아님.
- 학습평균은DR/외란/전목표범위포함이며native중앙평가/바닥시연과다른통계. 이전/현재goal 난이도가달라1.93vs4.35를policy정밀도단독비교로쓸수없음.
- 확대된범위는더다양한전신자세·팔branch·방향을요구한다. 기존base_height−5/stand_still+1을유지하면서arm位置reward0.8*exp(−2*L1/1)를사용하여자세유지와EE정밀도사이의tradeoff가존재. 이전감사에서현재의height이득+0.0565/standstill이득+0.0162가EE reward손실−0.0132보다큰상태가관측됨.
- 같은world-target 시연에서는sampling이runtime에서꺼져있음. 범위가평가중고정좌표offset을더한것은아니며,학습된자세선호/조건분포를통한간접경로가후보. sampling,frame,threshold를각각분리한matched재학습이없어상류원인을수치적으로분담하지않음.

## 8. 수정 전에 우선 확인할 순서

1. 현재invariant좌표계와TCP를유지. 확인되지않은고정offset보정값을더하거나범위만좁혀서오차를가리지않음.
2. 원본DLS/PhysXarm모델의중력하정적편차제거와자세조건수/한계회피를별도검토. 예:실제PiPER 제어와맞는중력보상,정적오차를남기지않는reference/outer-loop 설계,IK branch/posture 관리. 실제내부보상/구동값확인없이실기gain/torque확정하지않음.
3. gain800시험은원인확인용으로만사용. 기존사용자결정400/40·18action/755/737·PPO/DR/Reward scale은미변경.
4. Arm loop의부하하정적오차를먼저분리한뒤,바닥task에서전신tilt를활용하도록자세보상tradeoff를검토. RR들림보상은별도로검증.
5. Sampling확대의순수학습영향은동일URDF/제어/초기가중치/seed에서sampling만바꾼비교가필요. 새장시간학습을지금실행하지않음.

## 보존 / 산출물

- 제어진단에서optimizer/policy학습0. 기존source·URDF·Reward·PPO·DR·checkpoint 변경없음. 기존B1 baseline 미접근/미수정.
- signed_offset_wrist.png, fixed_base_control_comparison.png.
- all8_metrics.json, segments.json, phases.json, holds.json, training_windows.json.
- frozen_ik.json, fixed_base_physx.json/npz, jacobian_gravity.json, sampling_orientation_change.json.
- FK/Jacobian 검증은고정베이스시험에서실행. TCP FK와PhysX의차이는1µm미만,Jacobian성분차이도약1e−6이내. 원래floating rollout의모든시점Jacobian을새로기록한시험은아님.
