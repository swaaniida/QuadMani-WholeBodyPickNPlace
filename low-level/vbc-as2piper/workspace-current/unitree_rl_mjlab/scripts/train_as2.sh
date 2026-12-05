#!/usr/bin/env bash
set -euo pipefail
umask 0002

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${repo_dir}/.cache/warp}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.forge.coreweave.com}"
# The Forge browser URL is not an SDK API endpoint.
if [[ "${WANDB_BASE_URL%/}" == "https://forge.coreweave.com/wandb" ]]; then
  export WANDB_BASE_URL="https://api.forge.coreweave.com"
fi

project_args=()
project_specified=false
for arg in "$@"; do
  case "$arg" in
    --agent.wandb-project|--agent.wandb-project=*) project_specified=true ;;
  esac
done
if ! "$project_specified"; then
  project_args=("--agent.wandb-project=${AS2_WANDB_PROJECT:-as2piper-unitree-gait}")
fi

"${repo_dir}/.venv/bin/python" "${repo_dir}/scripts/apply_mjlab_cuda_compat.py"
cd "${repo_dir}"
exec "${repo_dir}/.venv/bin/python" "${repo_dir}/scripts/train.py" "$@" "${project_args[@]}"
