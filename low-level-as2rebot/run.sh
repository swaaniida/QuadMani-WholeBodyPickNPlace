#!/usr/bin/env bash
# Usage: ./run.sh --mode check|train|evaluate ...   Isaac Gym location can be set with ISAACGYM_PYTHON.
set -euo pipefail
umask 0002
cd "$(dirname "${BASH_SOURCE[0]}")"
[ -f env.local ] && . ./env.local
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MAX_JOBS="${MAX_JOBS:-2}"
export WANDB_ENTITY="${WANDB_ENTITY:-quadruped_capstone}"
export ISAACGYM_PYTHON="${ISAACGYM_PYTHON:-$PWD/../third_party/isaacgym/python}"
[ -d "$ISAACGYM_PYTHON/isaacgym" ] || { echo "Isaac Gym not found: $ISAACGYM_PYTHON (set ISAACGYM_PYTHON)"; exit 1; }
SHARED_WANDB="$PWD/../low-level-as2piper-head-orin-deploy/.wandb_deps"; EXTRA=""
[ -d "$SHARED_WANDB" ] && EXTRA="$SHARED_WANDB:"
export PYTHONPATH="$EXTRA$PWD:$PWD/.deps:$PWD/rsl_rl_local:$ISAACGYM_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$PWD/.torch_extensions}"
# conda environments need their own libpython; CPU-only machines need a libcuda stub to import Isaac Gym.
[ -n "${CONDA_PREFIX:-}" ] && export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
[ -d /usr/lib/wsl/lib ] && export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so'; then for d in /usr/local/cuda*/compat; do [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}" && break; done; fi
exec "${PYTHON:-python3}" -m as2rebot.run "$@"
