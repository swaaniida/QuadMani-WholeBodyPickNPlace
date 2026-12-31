#!/bin/bash
# name preset extra-args seed : training from random weights, then noise-free evaluation without delay
cd $F; export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps
nice -n 5 ./run.sh --mode train --preset $2 $3 --iterations 801 --num-envs 256 --seed $4 --wandb disabled --name $1 > runs/$1.log 2>&1
nice -n 5 ./run.sh --mode evaluate --delay 0 --checkpoint runs/$1/model_400.pt runs/$1/model_800.pt > runs/$1.eval 2>&1
