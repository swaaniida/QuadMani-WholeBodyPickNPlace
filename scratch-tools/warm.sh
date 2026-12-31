#!/bin/bash
# NAME SEED args... : continue from the PiPER policy for 600 iterations, evaluate with the action delay
cd $S/fz3; export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps
n=$1$2; s=$2; shift 2
nice -n 5 ./run.sh --mode train "$@" --seed $s --init-checkpoint checkpoints/piper70N_45000.pt --iterations 601 --num-envs 256 --wandb disabled --name $n > runs/$n.log 2>&1
nice -n 5 ./run.sh --mode evaluate --delay 1 --checkpoint runs/$n/model_45200.pt runs/$n/model_45400.pt runs/$n/model_45600.pt > runs/$n.eval 2>&1
