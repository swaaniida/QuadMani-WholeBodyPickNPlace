S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; W=/data/team/users/suhwan/vbc-as2piper; N=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/g4/new; cd $N
export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=$W/third_party/isaacgym/python TORCH_EXTENSIONS_DIR=$S/fz2/.torch_extensions
for d in /usr/local/cuda*/compat; do export LD_LIBRARY_PATH=$d:$LD_LIBRARY_PATH; done
export PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps:$N:$N/rsl_rl_local:$ISAACGYM_PYTHON
n=$1; f=$(find $S/ck1000 \( -type f -o -type l \) -name $n.pt | head -1); i=0
for o in "-6,-3" "0,3" "6,9" "12,16"; do i=$((i+1)); (timeout 110 python3 $S/motion/tilt.py $f $S/motion/npz/tilt_${n}_$i.npz " $o" > $S/motion/tilt_${n}_$i.txt 2>&1) & done; wait
grep -hE '^R |Error:' $S/motion/tilt_${n}_?.txt
