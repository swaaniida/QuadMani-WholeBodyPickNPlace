export AS2REBOT_DEVICE=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ISAACGYM_PYTHON=/data/team/users/suhwan/vbc-as2piper/third_party/isaacgym/python
export PYTHONPATH=$PWD:$PWD/rsl_rl_local:$ISAACGYM_PYTHON:/data/team/users/suhwan/vbc-as2piper/low-level-as2piper-head-orin-deploy/.wandb_deps
export TORCH_EXTENSIONS_DIR=$PWD/.torch_extensions
for d in /usr/local/cuda*/compat; do export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
