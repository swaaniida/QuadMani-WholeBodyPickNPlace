# EE 최대 반경 검토

권장: 최대 반경 0.80 → 0.60m. 배포 검증 완료값이 아닌 보수적인 다음 설정 후보이다. 이번 작업에서는 학습 설정을 변경하지 않았다.

## 방법

현재 카메라 포함 URDF를 변환한 MuJoCo 모델. 반경 0.50/0.55/0.60/0.65/0.70/0.80m, 바닥 0.02m·고도각 0/30/60도, 방위각 0/1.2rad, standing 및 몸통 20도 pitch-down/6cm lowering. 총 96개 목표/몸통 조합에서 3개 초기 seed의 bounded 6D IK, URDF 질량에 따른 정적 중력 토크 계산. 기존 orientation 식 alpha-elevation 유지, orientation perturbation 0. IK 성공 기준 위치 2mm/방향 1도. 유한 local search이므로 실패를 전역 도달 불가능의 증명으로 간주하지 않는다.

## 전방 바닥 목표

| 반경 | standing IK 위치 잔차 | crouch IK 위치 잔차 | crouch 최대 절대 팔 중력 토크 |
|---|---:|---:|---:|
| 0.60m | 41.27mm | <0.01mm | 9.45Nm |
| 0.65m | 68.16mm | <0.01mm | 10.49Nm |
| 0.70m | 100.11mm | <0.01mm | 11.52Nm |
| 0.80m | 173.41mm | 41.46mm | 유효 IK 해 없음 |

0.60m 바닥 목표에서도 standing만으로 해결되지 않아 whole-body crouch가 필요하다. 반경 축소는 body 사용을 제거하는 조치가 아니다. 0.65/0.70m 바닥 목표도 지정 crouch에서 IK가 가능하므로 절대 불가능 경계로 주장하지 않는다. 0.60m는 여유를 확보하기 위한 운용 후보이다.

같은 모델에서 수평 전방 목표의 최대 절대 팔 중력 토크: 0.60m 10.48Nm, 0.65m 11.75Nm, 0.70m 13.09Nm. 현행 모델 effort=100Nm는 실기 검증값이 아니므로 이 수치만으로 실제 토크 포화/안전성을 판정하지 않는다. 반경을 줄여도 PD의 정적 EE 오차가 사라지지는 않는다.

## 범위와 한계

현재 가상 중심 z=0.4563069024m에서 rmax=0.60m, 고도각 상한 60도를 유지하면 최고 목표 높이 0.9759221447m. 바닥 z=0.02m/방위각 0에서 목표 x=0.6362192595m(정확값은 아래 재계산 출력 참고). 가상 중심과 실제 arm base는 crouch 중 달라진다.

반경만 줄여 모든 각도/방향/작은 반경의 조합을 보장할 수 없다. 특정 crouch에서 실패한 상단 목표가 standing에서는 가능했다. 몸통 자세 선택, 그리퍼 방향, 관절 한계가 중요하다. 이번 계산은 collision, leg IK, CoM, 지지력, 동적 토크, DR, orientation perturbation, PhysX rollout을 검증하지 않았다. 기존 45k policy에서 관측된 유리/불리한 IK branch 및 중력에 따른 정적 오차는 별도 문제로 유지된다.

## 적용안

다음 검토 설정은 pos_l=[0.35,0.60], 고도 상한은 rmax와 일관되게 계산. 중심/각도/방향식/Gain/reward/PPO 유지. 기존 45k 코드는 덮어쓰지 않고 별도 실험 설정에서 변경 후 평가한다. 온라인 IK bank/유효성 필터는 추가하지 않는다.

원시 결과: radius_candidates.json. 재실행: unitree_rl_mjlab/.venv/bin/python reports/ee_offset_audit_20261120/radius_candidates.py
