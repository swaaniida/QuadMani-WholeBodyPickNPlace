umask 0002; mkdir -p /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_yaw /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_lean_reward
cp /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/756c4d79-d405-40c5-a09b-91363684c37c/scratchpad/hy/*.py /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_yaw/; cp /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/3399a7fc-0475-41db-827a-c2968fe88408/scratchpad/lr/*.py /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/3399a7fc-0475-41db-827a-c2968fe88408/scratchpad/lr/prereg.md /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_lean_reward/
chmod 664 /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_yaw/* /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/hw2_lean_reward/*
cat >> /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/research/lean_experiment_plan.md <<'P'

## 56. 지연 시험 2,900회 경과와 숙임 분석 (1/1 00:25, 판정 아님)

- **지연 시험 ±25 (2,650 → 2,900회):** 바닥 10.9 → 8.9도, pitch 뺀 다리 2.81 → 2.85, yaw 오차 0.423 → 0.415, 넘어짐 0.050 → 0.051.
- **V4에서 지연을 켰을 때(6,000회):** yaw 0.286 → 0.386(50회 뒤) → 0.352(300회 뒤) → 0.347(600회 뒤) → 0.328(2,000회 뒤), pitch 뺀 다리 2.95 → 2.69 → 2.83 → 2.87 → 2.92, 넘어짐 0.021 → 0.019 → 0.011 → 0.007. HW2의 회복은 이보다 느리다. 회차와 팔이 달라 참고만 한다.
- **HW2c 3,090회(n=47):** 바닥 8.8도, pitch 뺀 다리 3.11, yaw 0.289, 넘어짐 0.062(2,850회 0.079에서 줄었다).
- **hw2_lean_reward.md:** 바닥 목표의 보상 합계는 8.6~12도에서 평평하고 12도를 넘으면 준다. 새 하드웨어나 숙임 가중치가 더 숙이게 했다는 증거는 없다. 1,600 → 2,200회의 증가는 보상과 반대 방향이었다. 그래서 숙임 가중치는 바꾸지 않는다.
P
