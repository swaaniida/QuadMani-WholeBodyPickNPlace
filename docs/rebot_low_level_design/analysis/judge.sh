# usage: judge.sh NAME ; downloads a checkpoint, then runs the full evaluation, the 16 VBC items (both turns) and the push test at the same time
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; n=$1
(cd /tmp; export WANDB_DIR=/tmp PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps; timeout 60 python3 $S/getck.py $S/hw2/dl $n.pt >/dev/null 2>&1)
F=$(find $S/hw2/dl -name $n.pt | head -1); test -s "$F" || { echo NOFILE; exit 1; }
mkdir -p $S/yb/$n
bash $S/full.sh $n > $S/full_$n.out 2>&1 &
timeout 580 python3 /data/team/users/suhwan/vbc-as2piper/docs/rebot_low_level_design/analysis/vbc16/yaw_both.py $S/yb/$n $F --jobs 3 > $S/yb/$n.txt 2>&1 &
timeout 500 bash $S/push/go.sh $n > $S/push/$n.out 2>&1 &
wait; cut -c1-200 $S/full_$n.out | grep -vE 'carb.gym'; grep -E '^\||^passed|^turning' $S/yb/$n.txt | cut -c1-250; cut -c1-400 $S/push/$n.out
