#!/bin/bash
# Usage: bash setup_rig.sh <empty scratch folder>. Copies the deploy code there; the project folders are only read.
set -e; umask 0002
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; P="$(cd "$H/../../../.." && pwd)"; mkdir -p "$1"; R="$(cd "$1" && pwd)"
[ -z "$(ls -A "$R")" ] || { echo "folder is not empty: $R"; exit 1; }
cd "$P/low-level-as2piper-head-orin-deploy"
for d in legged_gym resources rsl_rl_local force_ablation validation .deps .wandb_deps .torch_extensions; do [ -e "$d" ] && cp -rL "$d" "$R/"; done
patch -s -p1 -d "$R" < "$H/manip_loco.patch"
cp "$H/as2_rebot_config.py" "$R/legged_gym/envs/manip_loco/"
mkdir -p "$R/resources/robots/as2rebot/urdf" "$R/out"; python3 "$H/make_urdf.py" "$R/resources/robots/as2rebot/urdf/as2rebot_training.urdf"
cat > "$R/env.sh" <<X
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled MAX_JOBS=2 CUDA_VISIBLE_DEVICES= EXPD="$R/out" LD_LIBRARY_PATH=/usr/local/cuda-11.7/compat TORCH_EXTENSIONS_DIR="$R/.torch_extensions"
export PYTHONPATH="$R/.wandb_deps:$R:$R/.deps:$R/rsl_rl_local:$P/third_party/isaacgym/python:$H"
cd "$R"
X
echo "ready: . $R/env.sh"
