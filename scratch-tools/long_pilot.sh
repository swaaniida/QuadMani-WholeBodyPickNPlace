#!/bin/bash
# continue NAME to 1,600 iterations, or train NAME from scratch when more arguments follow
cd $F; export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps
n=$1; shift
if [ $# = 0 ]; then nice -n 5 ./run.sh --mode train --resume runs/$n --wandb disabled > runs/$n.log 2>&1; M="runs/$n/model_1200.pt runs/$n/model_1600.pt"
else nice -n 5 ./run.sh --mode train "$@" --iterations 801 --num-envs 256 --wandb disabled --name $n > runs/$n.log 2>&1; M="runs/$n/model_400.pt runs/$n/model_800.pt"; fi
nice -n 5 ./run.sh --mode evaluate --delay 0 --checkpoint $M > runs/$n.eval 2>&1
