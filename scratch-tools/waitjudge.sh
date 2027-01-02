# usage: waitjudge.sh NAME... ; waits for each checkpoint in turn, then evaluates it. Evaluations of parallel queues take turns (lock), so the CPU is not overloaded.
S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; cd /tmp
get(){ (export WANDB_DIR=/tmp PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps; timeout 50 python3 $S/getck.py $S/hw2/dl $1.pt >/dev/null 2>&1); [ -n "$(find $S/hw2/dl -name $1.pt -size +0)" ]; }
for n in "$@"; do ok=0; for i in $(seq 900); do get $n && { ok=1; break; }; sleep 60; done; [ $ok = 1 ] || { echo "$n not uploaded"; continue; }
( flock 9
bash $S/judge.sh $n > $S/judge_$n.out 2>&1 & (sleep 20; bash $S/slack.sh $n > $S/frm/o_$n.txt 2>&1) & wait ) 9>$S/judge.lock
echo "=== $n $(date +%T) $(sha256sum $(find $S/hw2/dl -name $n.pt | head -1) | cut -c1-16)"; grep -E '^n_|^\| |^passed|pushes' $S/judge_$n.out | cut -c1-240; grep fric $S/full_$n.out | cut -c1-110; grep -E '^(forward_0.4|backward_0.4)' $S/hw2/yaw/n_${n}_d1/log | cut -c1-66; sed '/^sl_/,$d' $S/frm/o_$n.txt | grep -E 'z 5 d(45|55)'; done
