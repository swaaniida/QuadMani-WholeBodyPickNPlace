# usage: go.sh NAME... ; standing sideways-push test, 20 ms delay, 2,560 pushes per policy, checkpoints already in hw2/dl
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; A=/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/falls
source /dev/stdin <<<"$(head -2 $S/sag.sh | sed 's/; date +%T//')"; cd /data/team/users/suhwan/vbc-as2piper/low-level-as2rebot; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rsl_rl_local:$PYTHONPATH OMP_NUM_THREADS=2
base=$(find $S/hw2/dl -name HW2c_4000.pt | head -1)
for n in "$@"; do f=$(find $S/hw2/dl -name $n.pt | head -1); (timeout 400 python3 $A/stand.py $S/push/$n.npz $base $f '{"delay":1}' > $S/push/$n.log 2>&1; grep pushes $S/push/$n.log || tail -3 $S/push/$n.log) & done; wait
