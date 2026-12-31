umask 0002; W=/data/team/users/suhwan/vbc-as2piper
cat >> $W/docs/rebot_low_level_design/research/lean_experiment_plan.md <<'E'

## 33. V4_seed2 2,600회 "맞음", V4를 기본 구조로 정함. diag_V4_delay6k 시작 (12/31 15:10)

- ±25회(50개, W&B 확인): 바닥 +7.31°, 공중 −0.19°, 넘어짐 0.04. 적용한 세 자세 조건을 모두 채웠다. pitch 뺀 다리 3.01 (moai-eddy 보고, seed 1 3.04).
- **V4를 기본 구조로 정한다.** 두 seed 모두 1,600/2,000/2,600회 통과. 후진과 지연까지 확인한 것은 아니다. seed 2는 2,600회 저장본(V4s2_2600.pt, sha 35450b73cdb43eb7)에서 이어 갈 수 있게 보존했다.
- diag_V4_delay6k(W&B 4bl57f6z, b5f2dbb6): 6,001회부터. W&B 설정을 직접 비교해 학습에 영향을 주는 차이가 지연 시작(240,000 → 144,000 step)뿐임을 확인했다.
- 지연을 켠 직후 넘어짐이 한 회 최대 0.57까지 올랐다가 6,015회부터 0.05 이하(moai-eddy 보고). 이것은 학습 중 값이며, 판정은 31절대로 6,800회 CPU 평가로 한다.
E
sed -i 's/^| `diag_V4_delay6k` .*$/| `diag_V4_delay6k` (V4 seed 1의 6,000회에서 지연 학습 시험) | `4bl57f6z` | `b5f2dbb6` |/' $W/github-export-tools/backup-as2rebot/README_KO.md
grep -n delay6k $W/github-export-tools/backup-as2rebot/README_KO.md
