# Reward 비영 프레임 비율 비교

기준: 각 환경의50Hz policy tick 하나를 환경-프레임으로 계산. 평지/rough×정지/전진/회전/복합 각8환경, 초기2초 제외38초. 모델당121,600환경-프레임. 표는 계산된 weighted reward !=0의 비율이며 설정상활성 여부나 gradient활성 비율이 아니다.

AS2 200N은 현재70N 정책의 동일 힘 기록 후처리이고 재학습 결과가 아니다. 재설정 후2초 gate 유지. 아주 작은 비영 값도 포함되며 abs(weighted)>1e-6 비율은CSV/JSON에 별도 보존.

| 항목 | 원본 B1 VBC | AS2 70N | AS2 200N 재계산 |
|---|---:|---:|---:|
| leg/action_rate | 100.0000% | 100.0000% | 100.0000% |
| leg/alive | 100.0000% | 100.0000% | 100.0000% |
| leg/ang_vel_xy | 100.0000% | 100.0000% | 100.0000% |
| leg/base_height | 100.0000% | 100.0000% | 100.0000% |
| leg/collision | 1.6061% | 0.1308% | 0.1308% |
| leg/delta_torques | 100.0000% | 100.0000% | 100.0000% |
| leg/dof_acc | 100.0000% | 100.0000% | 100.0000% |
| leg/dof_pos_limits | 0.0247% | 0.0000% | 0.0000% |
| leg/feet_air_time | 6.1694% | 7.8799% | 7.8799% |
| leg/feet_contact_forces | 0.0370% | 57.5987% | 2.4202% |
| leg/feet_drag | 99.9523% | 89.8232% | 89.8232% |
| leg/feet_height | 75.0000% | 71.6086% | 71.6086% |
| leg/feet_jerk | 0.0000% | 83.2599% | 83.2599% |
| leg/hip_pos | 100.0000% | 100.0000% | 100.0000% |
| leg/lin_vel_z | 100.0000% | 100.0000% | 100.0000% |
| leg/roll | 100.0000% | 100.0000% | 100.0000% |
| leg/stand_still | 25.0000% | 25.0000% | 25.0000% |
| leg/torques | 100.0000% | 100.0000% | 100.0000% |
| leg/tracking_ang_vel | 100.0000% | 100.0000% | 100.0000% |
| leg/tracking_contacts_shaped_force | 95.1423% | 61.2952% | 61.2952% |
| leg/tracking_contacts_shaped_vel | 100.0000% | 75.0000% | 75.0000% |
| leg/tracking_lin_vel_max | 100.0000% | 100.0000% | 100.0000% |
| leg/walking_dof | 75.0000% | 75.0000% | 75.0000% |
| leg/work | 100.0000% | 100.0000% | 100.0000% |
| arm/tracking_ee_world | 100.0000% | 100.0000% | 100.0000% |

## 97.2%와57.6%의 구분

| 지표 | 값 | 분모/적용 |
|---|---:|---|
| 평지 전진: 한 발 이상70N초과 |97.1908%|해당 조건8환경×1900프레임, reset gate 미적용|
| 평지 전진: 실제70N reward 비영 |82.1513%|같은 조건, reset 후2초 gate 적용|
| 전체8조건: 실제70N reward 비영 |57.5987%|평지/rough×4명령 전체, gate 적용|
| 평지 전진: 한 발 이상200N초과 |2.5592%|동일 힘 기록, gate 미적용|
| 평지 전진: 실제200N reward 비영 |1.8750%|같은 조건, gate 적용|
| 전체8조건: 실제200N reward 비영 |2.4202%|전체, gate 적용|

정리:97.2%와57.6%는 서로 다른조건과gate기준의수치다.97.2%는4발각각의초과비율도아니다. 평지 전진의 발별 시간 표본 중70초과 비율은45.77%다.

## 주요 해석

- 원본 contact force는40 기준이지만net force가 아닌sensor6 wrench norm을사용. 실제비영45/121600=0.0370%. AS2 70N과같은물리적기준이아니다.
- 원본feet_jerk는구현상항상0. AS2에서는수정후83.26%에서작동. contact force만변경된계가아니다.
- 원본contact shaping은정지에도작동하고weighted양수. AS2는정지에서0이며weighted음수. 비영빈도가비슷해도학습방향은같지않다.
- stand_still25%,walking_dof75%는본평가의명령구성비율. 실제학습전체의정지비율을의미하지않는다.
- feet_air_time는착지이벤트,collision/limit은조건부벌점이라드물게작동하는것이정상일수있다. 빈도만으로중요도/부호정확성/학습효과를판단하지않는다.
- alive는항상비영이지만정상비종료프레임사이에서는행동선호를만들지않는상수다. delta_torques등100%도미세한실수변동을포함할수있다.

## Contact force 조건별 실제 비영 비율

| 지면 | 명령 | 원본VBC | AS2 70N | AS2 200N 재계산 |
|---|---|---:|---:|---:|
| flat | stand | 0.0000% | 84.2105% | 0.0000% |
| flat | forward | 0.0000% | 82.1513% | 1.8750% |
| flat | turn | 0.0000% | 83.8421% | 7.9868% |
| flat | forward_turn | 0.0000% | 80.8553% | 2.2697% |
| rough | stand | 0.0000% | 31.4211% | 0.6908% |
| rough | forward | 0.2763% | 29.7697% | 1.9474% |
| rough | turn | 0.0000% | 36.3684% | 2.8618% |
| rough | forward_turn | 0.0197% | 32.1711% | 1.7303% |

소스: activation_rates.py. 전체통계: activation_rates.json, activation_aggregate.csv, activation_by_condition.csv. 설정/코드/체크포인트 변경, 학습/신규rollout 없음.
