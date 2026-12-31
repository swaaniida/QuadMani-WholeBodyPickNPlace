S=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad; W=/data/team/users/suhwan/vbc-as2piper; N=/tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/eec52b75-2be9-4b70-9414-8d673d59ebd3/scratchpad/g4/new; cd $N
export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=$W/third_party/isaacgym/python TORCH_EXTENSIONS_DIR=$S/fz2/.torch_extensions
for d in /usr/local/cuda*/compat; do export LD_LIBRARY_PATH=$d:$LD_LIBRARY_PATH; done
export PYTHONPATH=$W/low-level-as2piper-head-orin-deploy/.wandb_deps:$N:$N/rsl_rl_local:$ISAACGYM_PYTHON
for n in "$@"; do (f=$(find $S/ck1000 /tmp/claude-1101/-data-team-users-suhwan-vbc-as2piper/5dfeb4a3-1796-484c-bc02-eb03c8dbb845/scratchpad/ck -name $n.pt \( -type f -o -type l \) | head -1); timeout 90 python3 $S/motion/reach.py $f $S/motion/npz/reach_$n.npz > $S/motion/reach_$n.txt 2>&1) & done; wait
for n in "$@"; do grep -E 'distance|Error' $S/motion/reach_$n.txt; done
