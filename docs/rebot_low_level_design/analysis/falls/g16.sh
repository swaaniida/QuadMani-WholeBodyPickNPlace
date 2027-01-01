S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; A=/data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/falls
source /dev/stdin <<<"$(head -2 $S/sag.sh | sed 's/; date +%T//')"; cd /data/team/users/suhwan/vbc-as2piper/low-level-as2rebot; export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/rsl_rl_local:$PYTHONPATH OMP_NUM_THREADS=2
base=$(find $S/hw2/dl -name HW2c_4000.pt | head -1)
for n in final_1600 HW2_1600 V4_1600 HW2c_3200; do for d in 0 1; do f=$(find $S/hw2/dl -name $n.pt | head -1); o=$S/push/x_${n}_d$d; (timeout 400 python3 $A/stand.py $o.npz $base $f "{\"delay\":$d}" > $o.log 2>&1; grep pushes $o.log || tail -3 $o.log) & done; done; wait
