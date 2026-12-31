#!/bin/bash
# name preset crouch seed
cd $F; export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONPATH=/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps
extra=""; [ -n "$3" ] && extra="--crouch $3"
nice -n 5 ./run.sh --mode train --preset $2 $extra --init-checkpoint checkpoints/piper70N_45000.pt --iterations 400 --num-envs 256 --seed $4 --wandb disabled --name $1 > runs/$1.log 2>&1
nice -n 5 ./run.sh --mode evaluate --delay 1 --checkpoint runs/$1 > runs/$1.eval 2>&1
export PYTHONPATH=$PYTHONPATH:$F:$F/.deps:$F/rsl_rl_local:$ISAACGYM_PYTHON TORCH_EXTENSIONS_DIR=$F/.torch_extensions LD_LIBRARY_PATH=$(ls -d /usr/local/cuda*/compat | head -1)
for v in 0 0.4; do nice -n 5 python3 $S/stand.py runs/$1/model_45400.pt $v $1 2>/dev/null | grep ^STAND >> runs/$1.stand; done
